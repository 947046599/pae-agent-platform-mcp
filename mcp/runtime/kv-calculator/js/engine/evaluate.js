/* evaluate.js — 移植自 kv-cache-analyse/scripts/kvcap/evaluate.py
   evaluateCombo（5 大正交 KV 架构族：V4.1 / V4 / SWA-Hybrid / Linear-Hybrid / Single-Group Full）
   + evaluateFromParallelJson 编排 + evaluateFromConfig(preset input 直入)。
   (PP 分支仍保留:UI 已不提供 PP,但引擎/API 仍支持显式 pipeline_parallel_size。) */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, roundN, dget } = KVC.util;
  const { GIB, DEVICE_HBM_GB, loadMemoryDefaults, kvBytesPerToken, normalizeModelKey, classifyArchitecture } = KVC.common;
  const { normalizeDeviceFamily, resolveWorldSize, deviceHbmKey: resolveDeviceHbmKey } = KVC.device;
  const { resolveBlockLayout, resolveHybridBlockSize } = KVC.layout;
  const { v4kvLayout } = KVC.layoutV4;
  const { isV41, v41kvLayout, v41MaxConcurrency, v41ConcurrencySweep } = KVC.layoutV41;
  const { glmDsaLayout } = KVC.layoutGlm;
  const { effectiveConcurrency } = KVC.analysis;

  // chat 模板 token 的常量与换算放在 common.js（纯函数，便于单测）；这里只做再导出。
  const { chatTemplateTokens, CHAT_TEMPLATE_TOKENS } = KVC.common;

  /** Python repr(str) 近似(错误消息对拍用)。 */
  function pyRepr(s) {
    return "'" + String(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'") + "'";
  }
  /** Python f"{x:+g}" 近似(residual 日志用)。 */
  function fmtGsigned(x) {
    const s = String(Number(x.toPrecision(6)));
    return (x >= 0 ? "+" : "") + s;
  }

  /** 把 per-rank 的有效并发扫描扩成 DP 总数。
   *  vLLM 的 max_num_seqs 是每个 DP engine 的槽位；DP>1 时总并发 = Σ 各 rank。
   *  raw/effective 乘 dp；max_num_seqs 同步改为总数，供 KPI/曲线封顶。
   */
  function dpScaleEffectiveConcurrency(ec, dp, mnsPerRank) {
    if (!ec) return ec;
    const d = Math.max(1, Math.trunc(dp || 1));
    const mns = Math.max(1, Math.trunc(mnsPerRank || ec.max_num_seqs || 1));
    const out = Object.assign({}, ec, {
      max_num_seqs: mns * d,
    });
    if (Array.isArray(ec.sweep)) {
      out.sweep = ec.sweep.map((s) => {
        const raw = Number(s.raw_concurrency || 0) * d;
        const eff = Math.trunc(Number(s.effective_concurrency || 0)) * d;
        const scaled = Object.assign({}, s, {
          raw_concurrency: roundN(raw, 4),
          effective_concurrency: eff,
        });
        if (s.raw_steady_end !== undefined) scaled.raw_steady_end = roundN(Number(s.raw_steady_end || 0) * d, 4);
        if (s.steady_end_concurrency !== undefined) scaled.steady_end_concurrency = Math.trunc(Number(s.steady_end_concurrency || 0)) * d;
        if (s.raw_admission_wave1 !== undefined) scaled.raw_admission_wave1 = roundN(Number(s.raw_admission_wave1 || 0) * d, 4);
        if (s.admission_wave1_concurrency !== undefined) scaled.admission_wave1_concurrency = Math.trunc(Number(s.admission_wave1_concurrency || 0)) * d;
        return scaled;
      });
    }
    return out;
  }

  function deviceMapLookup(defaults, key, fallback, fallbackKey) {
    if (fallback === undefined) fallback = null;
    if (fallbackKey === undefined) fallbackKey = null;
    const devKey = String(dget(defaults, "device_hbm_key", null) || "");
    for (const mapKey of [key, fallbackKey]) {
      if (!mapKey) continue;
      const m = dget(defaults, mapKey, null) || {};
      for (const alias of Object.keys(m)) {
        if (devKey === alias || devKey.startsWith(alias)) return m[alias];
      }
    }
    return fallback;
  }

  /** kv_cache_manager.py:526-529: num_tokens_need_slot = (ctx - 1) + (1 + spec) + spec = ctx + 2*spec。
   *  Sync 与 Async 仅回收边界 inFlightTokens 不同（0 vs 1+spec），lookahead 恒为 2*spec。 */
  function computeLookahead(specTokens) {
    const spec = Math.max(0, Math.trunc(specTokens || 0));
    return 2 * spec;
  }

  /** SlidingWindow single-group terminal held blocks (alloc - skipped), per single_type_kv_cache_manager.py. */
  function swaGroupHeld(ctx, bs, window, lookahead, inFlightTokens) {
    const alloc = cdiv(ctx + lookahead, bs);
    const skipped = Math.floor(Math.max(0, ctx - inFlightTokens - window) / bs);
    return { alloc, skipped, held: Math.max(0, alloc - skipped) };
  }

  /** SlidingWindow admission Check #1 blocks (capped by window - 1 + inFlightCap), per kv_cache_manager.py:508-524. */
  function swaAdmissionBlocks(promptTokens, bs, window, inFlightCap, maxModelLen) {
    const baseCap = Math.max(Math.trunc(window || 0) - 1, 0) + inFlightCap;
    const capLen = maxModelLen > 0 ? Math.min(baseCap, maxModelLen) : baseCap;
    const cap = cdiv(capLen, bs) + 1;
    return Math.min(cdiv(Math.max(1, Math.trunc(promptTokens || 0)), bs), cap);
  }

  /** 公共线性/混合(SWA+Full 或 Mamba align) block-pool sweep(GLM-DSA 与 Legacy 共用)。 */
  function buildLinearSweep(usableBlocks, blockSize, inputLen, outputLen, overheadRt, mns, hitRates, opts) {
    const o = opts || {};
    const il = Math.max(0, Math.trunc(inputLen || 0));
    const ol = Math.max(0, Math.trunc(outputLen || 0));
    const fullCtx = il + ol;
    const specTok = Math.max(0, Math.trunc(o.specTokens || 0));
    const asyncOn = o.asyncScheduling === null || o.asyncScheduling === undefined
      ? true : Boolean(o.asyncScheduling);
    const lookahead = computeLookahead(specTok);
    const inFlightTok = asyncOn ? (1 + specTok) : 0;
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const mnbts = Math.max(0, Math.trunc(o.maxNumBatchedTokens || 0));
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const admOverhead = Math.max(0, Math.trunc(o.admOverhead !== undefined ? o.admOverhead : overheadRt));
    const admOverheadDelta = Math.max(0, admOverhead - Math.max(0, Math.trunc(overheadRt || 0)));
    const swWin = Math.max(0, Math.trunc(o.slidingWindow || 0));
    const numFullGroups = Math.max(1, Math.trunc(o.numFullGroups || 1));
    const numSwGroups = Math.max(0, Math.trunc(o.numSwGroups || 0));
    const hasSwa = numSwGroups > 0 && swWin > 0;
    const promptForAdm = mml > 0 ? Math.min(Math.max(1, il), mml) : Math.max(1, il);
    const swaAdmPerGroup = hasSwa ? swaAdmissionBlocks(promptForAdm, blockSize, swWin, inFlightCap, mml) : 0;
    const swaHeldPerGroup = (hasSwa && fullCtx > 0)
      ? swaGroupHeld(fullCtx, blockSize, swWin, lookahead, inFlightTok).held : 0;
    const fullTotalAlloc = (blockSize && fullCtx > 0) ? cdiv(fullCtx + lookahead, blockSize) : 0;
    const PS = KVC.poolSolver || null;
    const groups = (PS && blockSize)
      ? PS.buildLinearOrSwaGroups(blockSize, numFullGroups, hasSwa ? numSwGroups : 0, swWin, overheadRt)
      : null;

    const sweep = [];
    for (const p of hitRates) {
      const sharedLen = Math.trunc(il * Math.max(0, Number(p) || 0));
      const sharedPerGroup = (blockSize && sharedLen > 0) ? Math.floor(sharedLen / blockSize) : 0;
      const shared = numFullGroups * sharedPerGroup;
      const Lp = Math.max(1, il - sharedLen + ol);
      const fullPrivate = blockSize ? numFullGroups * Math.max(0, fullTotalAlloc - sharedPerGroup) : 0;
      const stEnd = blockSize ? (fullPrivate + numSwGroups * swaHeldPerGroup + overheadRt) : 0;

      // Admission Check #1 / Check #2 / multi-chunk peak
      let admReq, multiChunkPeak = 0, decode1Peak = stEnd;
      let life;
      if (PS && groups) {
        const adm = PS.evalAdmissionAndChunkPeak(groups, promptForAdm, sharedLen, {
          inFlightCap, maxModelLen: mml, mnbts, draftSlots: 0, spec: specTok,
          asyncOn, admOverheadDelta,
        });
        admReq = adm.required;
        multiChunkPeak = adm.multi_chunk_peak;
        decode1Peak = adm.decode1_peak;
        life = fullCtx > 0
          ? PS.evalDecodeLifetimeStats(groups, il, ol, specTok, asyncOn, sharedLen)
          : { start_held: 0, end_held: 0, peak_held: 0, peak_context_len: 0, sawtooth_delta: 0 };
      } else {
        const fullNew = blockSize ? numFullGroups * Math.max(0, cdiv(promptForAdm, blockSize) - sharedPerGroup) : 0;
        const check1 = fullNew + numSwGroups * swaAdmPerGroup + admOverhead;
        const cachedTokens = sharedPerGroup * blockSize;
        const privPrompt = Math.max(1, promptForAdm - cachedTokens);
        const chunkMain = mnbts > 0 ? Math.min(privPrompt, mnbts) : privPrompt;
        const chunkTokens = mml > 0 ? Math.min(mml, chunkMain + specTok) : (chunkMain + specTok);
        const check2 = blockSize ? ((numFullGroups + numSwGroups) * cdiv(chunkTokens, blockSize) + admOverhead) : 0;
        admReq = Math.max(check1, check2);
        multiChunkPeak = check2;
        life = { start_held: stEnd, end_held: stEnd, peak_held: stEnd, peak_context_len: fullCtx, sawtooth_delta: 0 };
      }

      const stPeak = life.peak_held;
      let tiers;
      if (PS) {
        tiers = PS.solveConcurrencyTiers(usableBlocks, admReq, shared, life, mns);
      } else {
        let raw = 0.0, eff = 0;
        if (!stPeak) {
          raw = mns; eff = mns;
        } else if (usableBlocks >= admReq + shared && usableBlocks >= stPeak + shared) {
          raw = Math.min(1 + (usableBlocks - admReq - shared) / stPeak, (usableBlocks - shared) / stPeak);
          eff = Math.max(0, Math.min(mns, Math.floor(raw)));
        } else {
          raw = (usableBlocks - shared) / stPeak;
          eff = 0;
        }
        tiers = {
          raw_sawtooth_safe: roundN(Math.max(0, raw), 4), eff_sawtooth_safe: eff,
          raw_steady_end: roundN(Math.max(0, raw), 4), eff_steady_end: eff,
          raw_admission_wave1: roundN(Math.max(0, raw), 4), eff_admission_wave1: eff,
        };
      }
      sweep.push({
        hit_rate: p,
        shared_prefix_blocks: shared,
        private_len: Lp,
        steady_blocks: life.end_held,
        peak_held_blocks: stPeak,
        start_held_blocks: life.start_held,
        sawtooth_delta: life.sawtooth_delta,
        admission_required_blocks: admReq,
        multi_chunk_peak_blocks: multiChunkPeak,
        decode1_peak_blocks: decode1Peak,
        raw_concurrency: tiers.raw_sawtooth_safe,
        effective_concurrency: tiers.eff_sawtooth_safe,
        raw_steady_end: tiers.raw_steady_end,
        steady_end_concurrency: tiers.eff_steady_end,
        raw_admission_wave1: tiers.raw_admission_wave1,
        admission_wave1_concurrency: tiers.eff_admission_wave1,
      });
    }
    return sweep;
  }

  /** 计算 async_scheduling 在飞批次深度(vllm/config/vllm.py:589-599 & platform.py:952-958)。 */
  function resolveAsyncDepth(profile, deviceType, asyncScheduling, useV2ModelRunner, pipelineParallelSize) {
    const isV41A5 = Boolean(profile && isV41(profile))
      && normalizeDeviceFamily(deviceType || "") === "A5";
    const useV2Default = (useV2ModelRunner !== undefined && useV2ModelRunner !== null)
      ? Boolean(useV2ModelRunner)
      : isV41A5;
    const asyncOn = asyncScheduling === null || asyncScheduling === undefined || Boolean(asyncScheduling);
    const pp = Math.max(1, Math.trunc(pipelineParallelSize || 1));
    if (!asyncOn) return pp;
    return useV2Default ? pp + 1 : (pp <= 1 ? 2 : pp);
  }

  /** 解析单卡预算名义链与结构估算分量(peak activation / non-torch / HCCL 明细)。 */
  function resolveMemComponents(combo, opts, profile, defaults, mns) {
    const dp = Math.trunc(combo.dp);
    const tp = Math.trunc(combo.tp);
    const hbm = parseFloat(dget(defaults, "npu_hbm_gb", null) !== null ? defaults.npu_hbm_gb : 64);
    const osRes = parseFloat(dget(defaults, "os_reserved_gb", null) !== null ? defaults.os_reserved_gb : 3.5);
    const util = parseFloat(dget(defaults, "gpu_memory_utilization", null) !== null ? defaults.gpu_memory_utilization : 0.9);
    const dims = opts.memModelDims || {};
    const extraDims = (KVC.memModel && KVC.memModel.extractActivationDims)
      ? KVC.memModel.extractActivationDims(opts.rawModelConfig || profile, profile) : {};
    const hidden = Math.trunc(dims.hidden || extraDims.hidden || dget(profile, "hidden_size", null) || 0);
    const topk = Math.trunc(dims.topk || extraDims.topk || dget(profile, "num_experts_per_tok", null)
      || dget(profile, "moe_topk", null) || dget(profile, "num_experts_per_token", null)
      || dget(profile, "moe_top_k", null) || 0);
    const nExp = Math.trunc(dims.nExp || extraDims.nExp || dget(profile, "n_routed_experts", null)
      || dget(profile, "num_experts", null) || dget(profile, "num_local_experts", null)
      || dget(profile, "moe_num_experts", null) || 0);
    const intermediateSize = Math.trunc(dims.intermediateSize || extraDims.intermediateSize || 0);
    const isVL = dims.isVL !== undefined ? Boolean(dims.isVL) : Boolean(extraDims.isVL);
    const visionHidden = Math.trunc(dims.visionHidden !== undefined ? dims.visionHidden : (extraDims.visionHidden || 0));
    const visionInter = Math.trunc(dims.visionInter !== undefined ? dims.visionInter : (extraDims.visionInter || 0));
    const visionHeads = Math.trunc(dims.visionHeads !== undefined ? dims.visionHeads : (extraDims.visionHeads || 0));
    const visionTokens = Math.trunc(dims.visionTokens !== undefined ? dims.visionTokens : (extraDims.visionTokens || 0));
    const isMoeFlag = Boolean(KVC.util.isMoeConfig(profile) || nExp > 0 || topk > 0);
    const epResolved = isMoeFlag ? Math.max(1, Math.trunc(dget(combo, "ep", null) || tp)) : 1;
    const enableEp = opts.enableExpertParallel !== undefined ? Boolean(opts.enableExpertParallel) : isMoeFlag;
    const mnbtsForMem = Math.max(1, Math.trunc(opts.maxNumBatchedTokens || 8192));
    const graphCountRaw = dget(defaults, "npu_graph_count", null);
    const graphCount = (graphCountRaw !== null && graphCountRaw !== undefined && Number.isFinite(Number(graphCountRaw)))
      ? Math.max(0, Number(graphCountRaw)) : 5;
    const cannRaw = dget(defaults, "cann_gb", null);
    const cannGB = (cannRaw !== null && cannRaw !== undefined && Number.isFinite(Number(cannRaw)))
      ? Math.max(0, Number(cannRaw)) : 1.0;

    const memStruct = KVC.memModel ? KVC.memModel.compute({
      hidden, topk, nExp, dp, tp, ep: epResolved,
      mnbts: mnbtsForMem, maxBS: mns, graphCount, cannGB,
      isMoe: isMoeFlag, enableEp, osGB: osRes, deviceType: opts.deviceType || "",
      intermediateSize, visionHidden, visionInter, visionHeads, visionTokens,
    }) : null;

    let peakAct, peakActSrc;
    if (opts.peakActivationOverride !== null && opts.peakActivationOverride !== undefined) {
      peakAct = parseFloat(opts.peakActivationOverride);
      peakActSrc = "explicit_override";
    } else {
      peakAct = memStruct ? memStruct.activation : 0;
      peakActSrc = "mem_model_structural";
    }

    const nonTorchOverride = opts.nonTorchOverride !== undefined ? opts.nonTorchOverride : null;
    let nonTorch, nonTorchSrc;
    if (nonTorchOverride !== null) {
      nonTorch = parseFloat(nonTorchOverride);
      nonTorchSrc = "explicit_override";
    } else {
      nonTorch = memStruct ? memStruct.nonTorch : 0;
      nonTorchSrc = "mem_model_structural";
    }

    let weightPerNpu, weightSrc;
    if (opts.weightPerNpuOverride !== null && opts.weightPerNpuOverride !== undefined) {
      weightPerNpu = parseFloat(opts.weightPerNpuOverride);
      weightSrc = opts.weightPerNpuSource || "ep_aware";
    } else {
      weightPerNpu = opts.weightGb / tp;
      weightSrc = "weight_gb/TP";
    }
    const residualMap = dget(defaults, "weight_residual_gb_per_rank_by_quant", null) || {};
    const quantKey = normalizeModelKey(opts.quantization || "");
    for (const alias of Object.keys(residualMap)) {
      if (quantKey.includes(alias) || quantKey.startsWith(alias)) {
        const weightResidual = parseFloat(residualMap[alias]);
        if (weightResidual) {
          weightPerNpu += weightResidual;
          weightSrc += `+residual(${fmtGsigned(weightResidual)})`;
        }
        break;
      }
    }

    const freeHbm = hbm - osRes;
    const vllmBudget = freeHbm * util;
    let budgetPerNpu = vllmBudget - weightPerNpu - peakAct - nonTorch;
    let availableKvDp = Math.max(0.0, budgetPerNpu);
    let poolBytes = availableKvDp * GIB;
    const kvMemOverride = parseFloat(dget(opts, "kvCacheMemoryGb", null));
    if (Number.isFinite(kvMemOverride) && kvMemOverride >= 0) {
      availableKvDp = kvMemOverride;
      budgetPerNpu = kvMemOverride;
      poolBytes = availableKvDp * GIB;
    }

    const npuGraphDefault = dget(defaults, "npu_graph_gb", null);
    const npuGraphGb = (npuGraphDefault !== null && npuGraphDefault !== undefined)
      ? parseFloat(npuGraphDefault)
      : (memStruct ? memStruct.aclgraph : 0);

    return {
      hbm, osRes, util, freeHbm, vllmBudget,
      peakAct, peakActSrc, nonTorch, nonTorchSrc,
      weightPerNpu, weightSrc, npuGraphGb,
      budgetPerNpu, availableKvDp, poolBytes,
      memComponents: Object.assign(memStruct || {
        activation: peakAct, activationBaseBytes: 0, activationMoeBytes: 0,
        activationFfnBytes: 0, activationVisionBytes: 0,
        hccl: 0, hcclDP: 0, hcclTP: 0, hcclEP: 0, hcclMC2: 0,
        aclgraph: npuGraphGb, cann: cannGB, os: osRes, nonTorch: nonTorch,
      }, {
        isMoe: isMoeFlag, enableEp, hidden, topk, nExp,
        intermediateSize, isVL, visionHidden, visionInter, visionHeads, visionTokens,
        dp, tp, ep: epResolved, mnbts: mnbtsForMem, maxBS: mns,
        graphCount, cannGB,
      }),
    };
  }

  /** V4.1 分层结构评估分支。 */
  function evalV41Branch(combo, opts, ctx, mem, v41Layout, asyncDepth, mns, mnsSource, hrs) {
    const dp = Math.trunc(combo.dp);
    const { inputLen, outputLen, weightSplit } = opts;
    const poolBpb = Math.trunc(v41Layout.pool_bytes_per_block) || 0;
    const numBlocks = poolBpb ? Math.floor(mem.poolBytes / poolBpb) : 0;
    const usableBlocksV41 = numBlocks > 0 ? numBlocks - 1 : 0;
    const steady = Math.trunc(v41Layout.steady_blocks_per_request) || 0;
    const transient = Math.trunc(v41Layout.transient_blocks_per_request) || 0;
    const required = Math.trunc(v41Layout.admission_required_blocks) || 0;
    const mml = Math.trunc(v41Layout.admission_length) || 0;
    const admAtMax = Math.trunc(v41Layout.admission_at_max_model_len) || 0;
    const runningHeld = Math.trunc(v41Layout.running_held_blocks_per_request) || steady;
    const peakHeld = Math.trunc(v41Layout.peak_held_blocks_per_request) || runningHeld;
    const startHeld = Math.trunc(v41Layout.start_held_blocks_per_request) || runningHeld;
    const prefillChunk = Math.trunc(v41Layout.prefill_chunk_blocks_per_request) || 0;
    const kvBound = v41MaxConcurrency(numBlocks, v41Layout, mns);
    // vllm/v1/core/kv_cache_utils.py:1094: 启动日志 Maximum concurrency 与 GPU KV cache size 使用完整 numBlocks (N)
    const maxConcVllm = admAtMax ? numBlocks / admAtMax : 0;
    const kvCacheSize = (admAtMax && mml) ? Math.trunc(maxConcVllm * mml) : 0;
    const v41PerReq = (inputLen + outputLen) * v41Layout.effective_bytes_per_token / GIB;
    const rawFitP0 = (usableBlocksV41 >= required && peakHeld > 0 && usableBlocksV41 >= peakHeld)
      ? Math.min(1 + Math.floor((usableBlocksV41 - required) / peakHeld), Math.floor(usableBlocksV41 / peakHeld))
      : 0;
    const sw = v41ConcurrencySweep(v41Layout, numBlocks, mns, inputLen, outputLen, hrs);
    const PS = KVC.poolSolver || null;
    const v41Groups = PS
      ? PS.buildV41Groups(v41Layout.block_size_resolved, v41Layout.sliding_window,
        v41Layout.sliding_window_groups, (v41Layout.state_blocks_per_request || 0) > 0)
      : null;
    const singleMaxInfo = (PS && v41Groups)
      ? PS.solveMaxSingleSeqLen(v41Groups, usableBlocksV41, {
        maxModelLen: mml,
        spec: v41Layout.spec_tokens || 0,
        asyncOn: v41Layout.async_scheduling !== false,
        inFlightCap: v41Layout.in_flight_tokens || 0,
      })
      : { max_tokens: mml > 0 ? Math.min(numBlocks * v41Layout.block_size_resolved, mml) : numBlocks * v41Layout.block_size_resolved };
    const v41Ec = {
      kv_cache_size: kvCacheSize,
      kv_cache_size_source: "v41_admission",
      max_num_seqs: mns,
      max_num_seqs_source: mnsSource,
      input_len: inputLen,
      output_len: outputLen,
      hit_rates: hrs.slice(),
      sweep: sw.length ? sw : [{
        hit_rate: 0,
        shared_prefix_blocks: 0,
        private_len: inputLen + outputLen,
        steady_blocks: steady,
        running_held_blocks: runningHeld,
        peak_held_blocks: peakHeld,
        start_held_blocks: startHeld,
        sawtooth_delta: Math.max(0, peakHeld - runningHeld),
        admission_required_blocks: required,
        raw_concurrency: kvBound,
        effective_concurrency: kvBound,
        steady_end_concurrency: kvBound,
        admission_wave1_concurrency: kvBound,
      }],
      formula: "v41_sawtooth_safe: min(1+floor((usableN-required)/peak_held), floor(usableN/peak_held)), cap mns",
      admission_required_blocks: required,
      steady_blocks_per_request: steady,
      transient_blocks_per_request: transient,
      prefill_chunk_blocks_per_request: prefillChunk,
      multi_chunk_peak_blocks: v41Layout.multi_chunk_peak_blocks || prefillChunk,
      decode1_peak_blocks: v41Layout.decode1_peak_blocks || runningHeld,
      running_held_blocks_per_request: runningHeld,
      peak_held_blocks_per_request: peakHeld,
      start_held_blocks_per_request: startHeld,
      sawtooth_delta: Math.max(0, peakHeld - runningHeld),
      peak_context_len: v41Layout.peak_context_len || (inputLen + outputLen),
      admission_at_max_model_len: admAtMax,
    };
    const blocksFitPerRank = sw.length ? Math.max(0, Math.floor(sw[0].raw_concurrency || 0)) : rawFitP0;
    const decode1ConcV41 = (PS && v41Groups)
      ? PS.evalAdmissionAndChunkPeak(v41Groups, inputLen, 0, {
        inFlightCap: v41Layout.in_flight_tokens || 0,
        maxModelLen: mml,
        mnbts: v41Layout.max_num_batched_tokens || mem.memComponents.mnbts,
        draftSlots: v41Layout.draft_slots || 0,
        spec: v41Layout.spec_tokens || 0,
        asyncOn: v41Layout.async_scheduling !== false,
        runningDecodes: Math.max(0, (sw.length ? sw[0].effective_concurrency : kvBound) - 1),
      }).decode1_peak
      : (v41Layout.decode1_peak_blocks || runningHeld);
    return Object.assign({}, combo, {
      context_len: ctx,
      weight_per_npu_gb: roundN(mem.weightPerNpu, 4),
      weight_per_npu_source: mem.weightSrc,
      weight_per_rank_split: weightSplit || null,
      os_reserved_gb: roundN(mem.osRes, 4),
      gpu_memory_utilization: roundN(mem.util, 4),
      free_hbm_gb: roundN(mem.freeHbm, 4),
      vllm_budget_gb: roundN(mem.vllmBudget, 4),
      peak_activation_gb: roundN(mem.peakAct, 4),
      non_torch_gb: roundN(mem.nonTorch, 4),
      npu_graph_gb: roundN(mem.npuGraphGb, 4),
      budget_per_npu_gb: roundN(mem.budgetPerNpu, 4),
      available_kv_gb: roundN(mem.availableKvDp, 4),
      kv_bytes_per_token: v41Layout.effective_bytes_per_token,
      kv_bytes_source: "v41_structural_layered",
      per_request_kv_gb: roundN(v41PerReq, 6),
      max_concurrency_memory_linear: v41PerReq > 0 ? Math.trunc(Math.floor(mem.availableKvDp / v41PerReq)) * dp : 0,
      block_size: v41Layout.block_size_resolved,
      bytes_per_block: poolBpb,
      num_blocks: numBlocks,
      num_blocks_per_request: required,
      typical_num_blocks_per_request: steady,
      overhead_blocks: 0,
      per_request_blocks: steady,
      kv_pool_tokens: numBlocks * v41Layout.block_size_resolved,
      max_concurrency_memory: Math.max(0, kvBound * dp),
      max_concurrency_typical: Math.max(0, kvBound * dp),
      max_concurrency_vllm: roundN(maxConcVllm, 4),
      peak_kv_cache_size: kvCacheSize,
      kv_cache_size: kvCacheSize,
      kv_cache_size_source: "v41_admission",
      steady_blocks_per_request: steady,
      transient_blocks_per_request: transient,
      prefill_chunk_blocks_per_request: prefillChunk,
      multi_chunk_peak_blocks: v41Layout.multi_chunk_peak_blocks || prefillChunk,
      decode1_peak_blocks: v41Layout.decode1_peak_blocks || runningHeld,
      decode1_peak_concurrent: decode1ConcV41,
      running_held_blocks_per_request: runningHeld,
      peak_held_blocks_per_request: peakHeld,
      start_held_blocks_per_request: startHeld,
      sawtooth_delta: Math.max(0, peakHeld - runningHeld),
      peak_context_len: v41Layout.peak_context_len || (inputLen + outputLen),
      admission_required_blocks: required,
      single_max_tokens: singleMaxInfo.max_tokens,
      single_max_detail: singleMaxInfo,
      max_concurrent_batches: asyncDepth,
      in_flight_tokens: v41Layout.in_flight_tokens,
      effective_concurrency: dpScaleEffectiveConcurrency(v41Ec, dp, mns),
      pd_concurrency: (PS && v41Groups)
        ? PS.solvePDConcurrency(v41Groups, usableBlocksV41, {
          inputLen: inputLen,
          outputLen: outputLen,
          dp: dp,
          maxModelLen: mml,
          mnbts: v41Layout.max_num_batched_tokens || mem.memComponents.mnbts,
          draftSlots: v41Layout.draft_slots || 0,
          spec: v41Layout.spec_tokens || 0,
          asyncOn: v41Layout.async_scheduling !== false,
          inFlightCap: v41Layout.in_flight_tokens || 0,
          needTruncate: true,
        })
        : null,
      v41_layout: v41Layout,
      mem_components: mem.memComponents,
      runtime_meta: {
        mns_per_rank: mns,
        max_num_batched_tokens: v41Layout.max_num_batched_tokens || mem.memComponents.mnbts,
        blocks_fit_per_rank: blocksFitPerRank,
        kv_cache_dtype: opts.kvCacheDtype || "auto",
        enable_sparse_li_c8: Boolean(opts.enableSparseLiC8),
        enable_sparse_sfa_c8: Boolean(opts.enableSparseSfaC8),
        classification: opts.archClass || null,
      },
    });
  }

  /** V4 分层结构评估分支。 */
  function evalV4Branch(combo, opts, ctx, mem, v4Layout, defaults, asyncDepth, mns, mnsSource, hrs) {
    const dp = Math.trunc(combo.dp);
    const { inputLen, outputLen, runtimeSpecTokens, weightSplit } = opts;
    const poolBpb = Math.trunc(v4Layout.pool_bytes_per_block) || 0;
    const nbpr = Math.trunc(v4Layout.num_blocks_per_request) || 0;
    const nbprTyp = Math.trunc(dget(v4Layout, "typical_num_blocks_per_request", null) || nbpr) || 0;
    const nbprVllm = Math.trunc(dget(v4Layout, "nbpr_vllm", null) || 0);
    const steadyBpr = Math.trunc(dget(v4Layout, "steady_blocks_per_request", null) || 0);
    const transientPool = Math.trunc(dget(v4Layout, "transient_blocks_per_pool", null) || 0);
    const maxModelLenV4 = Math.trunc(dget(v4Layout, "admission_length", null) || 0);
    const numBlocks = poolBpb ? Math.floor(mem.poolBytes / poolBpb) : 0;
    const usableBlocksV4 = numBlocks > 0 ? numBlocks - 1 : 0;
    const maxConc = nbpr ? Math.floor(usableBlocksV4 / nbpr) * dp : 0;
    const maxConcTyp = nbprTyp ? Math.floor(usableBlocksV4 / nbprTyp) * dp : 0;
    const maxConcurrentBatches = asyncDepth;
    const asyncOn = opts.asyncScheduling === null || opts.asyncScheduling === undefined
      ? true : Boolean(opts.asyncScheduling);
    const mnbts = Math.trunc(dget(opts, "maxNumBatchedTokens", null)
      || dget(defaults, "v4_max_num_batched_tokens", 8192) || 8192);
    const inFlightCap = maxConcurrentBatches * mnbts;
    const sd = dget(v4Layout, "steady_dims", null) || {};
    const ilW = Math.trunc(inputLen || 0), olW = Math.trunc(outputLen || 0);
    const specTok = Math.max(0, Math.trunc(runtimeSpecTokens || 0));
    const lookaheadTok = computeLookahead(specTok, asyncOn);
    const inFlightTok = asyncOn ? (1 + specTok) : 0;
    const profileV4 = opts.profile || null;
    const isDsparkV4 = specTok > 0 && (String(opts.specMethod || "").toLowerCase() === "dspark"
      || Boolean(profileV4 && (dget(profileV4, "dspark_markov_rank", null)
        || (Array.isArray(dget(profileV4, "dspark_target_layer_ids", null))
          && dget(profileV4, "dspark_target_layer_ids", null).length))));
    const draftSlotsV4 = isDsparkV4 ? Math.max(0, specTok - 1) : 0;
    const PS = KVC.poolSolver || null;
    const v4Groups = (PS && sd && sd.mla_block) ? PS.buildV4Groups(sd) : null;
    function _v4TransientBlocks(fullPromptTokens, shared4, shared128, sharedLen) {
      const F = Math.max(0, Math.trunc(fullPromptTokens || 0));
      if (!sd || !sd.mla_block || F <= 0) return 0;
      if (PS && v4Groups) {
        return PS.evalAdmissionAndChunkPeak(v4Groups, F, sharedLen || 0, {
          inFlightCap, maxModelLen: maxModelLenV4, mnbts, draftSlots: draftSlotsV4,
          spec: specTok, asyncOn,
        }).required;
      }
      const Ffull = maxModelLenV4 > 0 ? Math.min(F, maxModelLenV4) : F;
      const s4 = Math.max(0, Math.trunc(shared4 || 0));
      const s128 = Math.max(0, Math.trunc(shared128 || 0));
      // Check #1: full_sequence_must_fit (kv_cache_manager.py:508-524)
      const g0Adm = Math.max(0, cdiv(Ffull, sd.mla_block * 4) - s4);
      const g1Adm = Math.max(0, cdiv(Ffull, sd.mla_block * 128) - s128);
      const g2Adm = swaAdmissionBlocks(Ffull, sd.swa_block, sd.window, inFlightCap, maxModelLenV4);
      const g4Adm = swaAdmissionBlocks(Ffull, sd.c4_block, sd.c4_window, inFlightCap, maxModelLenV4);
      const g5Adm = swaAdmissionBlocks(Ffull, sd.c128_block, sd.c128_window, inFlightCap, maxModelLenV4);
      const check1 = g0Adm + g1Adm + 2 * g2Adm + g4Adm + g5Adm;
      // Check #2: first chunk prefill allocation (min(uncached, mnbts - draftSlots) + specTok)
      const privForChunk = Math.max(1, F - s4 * sd.mla_block * 4);
      const chunkTokens = Math.min(privForChunk, Math.max(1, mnbts - draftSlotsV4)) + specTok;
      const check2 = cdiv(chunkTokens, sd.mla_block * 4) + cdiv(chunkTokens, sd.mla_block * 128)
        + 2 * cdiv(chunkTokens, sd.swa_block) + cdiv(chunkTokens, sd.c4_block) + cdiv(chunkTokens, sd.c128_block);
      return Math.max(check1, check2);
    }
    const admInfoP0 = (PS && v4Groups && ilW > 0)
      ? PS.evalAdmissionAndChunkPeak(v4Groups, ilW, 0, {
        inFlightCap, maxModelLen: maxModelLenV4, mnbts, draftSlots: draftSlotsV4,
        spec: specTok, asyncOn,
      })
      : null;
    const transientRuntime = admInfoP0 ? admInfoP0.required : _v4TransientBlocks(inputLen, 0, 0, 0);
    const _admPages = (win, bs) => cdiv(
      Math.min(Math.max(Math.trunc(win || 0) - 1, 0) + inFlightCap, maxModelLenV4 || 0),
      bs) + 1;
    const admissionBlocksPerReq = sd.mla_block
      ? cdiv(maxModelLenV4, sd.mla_block * 4)
        + cdiv(maxModelLenV4, sd.mla_block * 128)
        + 2 * _admPages(sd.window, sd.swa_block)
        + _admPages(sd.c4_window, sd.c4_block)
        + _admPages(sd.c128_window, sd.c128_block)
      : 0;
    // vllm/v1/core/kv_cache_utils.py:1094: 启动日志 Maximum concurrency 与 GPU KV cache size 使用完整 numBlocks (N)
    const maxConcVllm = admissionBlocksPerReq ? numBlocks / admissionBlocksPerReq : 0.0;
    const peakKvCacheSize = maxModelLenV4 ? Math.trunc(maxConcVllm * maxModelLenV4) : 0;
    const blockSize = Math.trunc(v4Layout.block_size_resolved);
    const kvPoolTokens = numBlocks * blockSize;
    const v4Kvsize = peakKvCacheSize || kvPoolTokens;
    const v4KvsizeSrc = peakKvCacheSize ? "v4_peak_kv_cache_size" : "kv_pool_tokens_fallback";
    function _v4SteadyPages(fullLen, shared4, shared128) {
      if (!sd || Object.keys(sd).length === 0 || fullLen <= 0) return 0;
      const Ls = fullLen + lookaheadTok;
      const g0 = Math.max(0, cdiv(Ls, sd.mla_block * 4) - (shared4 || 0));
      const g1 = Math.max(0, cdiv(Ls, sd.mla_block * 128) - (shared128 || 0));
      const g2 = swaGroupHeld(fullLen, sd.swa_block, sd.window, lookaheadTok, inFlightTok).held;
      const g4 = swaGroupHeld(fullLen, sd.c4_block, sd.c4_window, lookaheadTok, inFlightTok).held;
      const g5 = swaGroupHeld(fullLen, sd.c128_block, sd.c128_window, lookaheadTok, inFlightTok).held;
      return g0 + g1 + 2 * g2 + g4 + g5;
    }
    const singleMaxInfoV4 = (PS && v4Groups)
      ? PS.solveMaxSingleSeqLen(v4Groups, usableBlocksV4, {
        maxModelLen: maxModelLenV4, spec: specTok, asyncOn, inFlightCap,
      })
      : { max_tokens: maxModelLenV4 > 0 ? Math.min(kvPoolTokens, maxModelLenV4) : kvPoolTokens };
    let v4Ec;
    let v4LifeP0 = null;
    if (sd && Object.keys(sd).length > 0) {
      const sweep = [];
      const bs4 = sd.mla_block * 4;
      const bs128 = sd.mla_block * 128;
      const fullLen = ilW + olW;
      for (const p of hrs) {
        const sharedLen = Math.trunc(ilW * Math.max(0, Number(p) || 0));
        const shared4 = sharedLen > 0 ? Math.floor(sharedLen / bs4) : 0;
        const shared128 = sharedLen > 0 ? Math.floor(sharedLen / bs128) : 0;
        const shared = shared4 + shared128;
        const privateInput = Math.max(0, ilW - sharedLen);
        const Lp = privateInput + olW;
        const admP = (PS && v4Groups && ilW > 0)
          ? PS.evalAdmissionAndChunkPeak(v4Groups, ilW, sharedLen, {
            inFlightCap, maxModelLen: maxModelLenV4, mnbts, draftSlots: draftSlotsV4,
            spec: specTok, asyncOn,
          })
          : null;
        const transAtP = admP ? admP.required : _v4TransientBlocks(ilW, shared4, shared128, sharedLen);
        const stEnd = _v4SteadyPages(fullLen, shared4, shared128);
        const life = (PS && v4Groups && fullLen > 0)
          ? PS.evalDecodeLifetimeStats(v4Groups, ilW, olW, specTok, asyncOn, sharedLen)
          : { start_held: stEnd, end_held: stEnd, peak_held: stEnd, peak_context_len: fullLen, sawtooth_delta: 0 };
        if (p === hrs[0]) v4LifeP0 = life;
        let tiers;
        if (PS) {
          tiers = PS.solveConcurrencyTiers(usableBlocksV4, transAtP, shared, life, mns);
        } else {
          let raw = 0.0, eff = 0;
          if (stEnd === 0) {
            if (usableBlocksV4 >= transAtP + shared) { raw = mns; eff = mns; }
          } else if (usableBlocksV4 >= transAtP + shared && usableBlocksV4 >= stEnd + shared) {
            raw = Math.min(1 + (usableBlocksV4 - transAtP - shared) / stEnd, (usableBlocksV4 - shared) / stEnd);
            eff = Math.max(0, Math.min(mns, Math.floor(raw)));
          } else {
            raw = 1 + (usableBlocksV4 - transAtP - shared) / stEnd;
            eff = 0;
          }
          tiers = {
            raw_sawtooth_safe: roundN(Math.max(0, raw), 4), eff_sawtooth_safe: eff,
            raw_steady_end: roundN(Math.max(0, raw), 4), eff_steady_end: eff,
            raw_admission_wave1: roundN(Math.max(0, raw), 4), eff_admission_wave1: eff,
          };
        }
        sweep.push({
          hit_rate: p,
          shared_prefix_blocks: shared,
          private_len: Lp,
          steady_blocks: life.end_held,
          peak_held_blocks: life.peak_held,
          start_held_blocks: life.start_held,
          peak_context_len: life.peak_context_len,
          sawtooth_delta: life.sawtooth_delta,
          admission_required_blocks: transAtP,
          multi_chunk_peak_blocks: admP ? admP.multi_chunk_peak : transAtP,
          decode1_peak_blocks: admP ? admP.decode1_peak : life.end_held,
          raw_concurrency: tiers.raw_sawtooth_safe,
          effective_concurrency: tiers.eff_sawtooth_safe,
          raw_steady_end: tiers.raw_steady_end,
          steady_end_concurrency: tiers.eff_steady_end,
          raw_admission_wave1: tiers.raw_admission_wave1,
          admission_wave1_concurrency: tiers.eff_admission_wave1,
        });
      }
      v4Ec = {
        kv_cache_size: v4Kvsize,
        kv_cache_size_source: v4KvsizeSrc,
        max_num_seqs: mns,
        max_num_seqs_source: mnsSource,
        input_len: ilW,
        output_len: olW,
        hit_rates: hrs.slice(),
        sweep: sweep,
        max_concurrent_batches: maxConcurrentBatches,
        transient_blocks_runtime: transientRuntime,
        peak_held_blocks_per_request: v4LifeP0 ? v4LifeP0.peak_held : steadyBpr,
        start_held_blocks_per_request: v4LifeP0 ? v4LifeP0.start_held : steadyBpr,
        sawtooth_delta: v4LifeP0 ? v4LifeP0.sawtooth_delta : 0,
        peak_context_len: v4LifeP0 ? v4LifeP0.peak_context_len : (ilW + olW),
        multi_chunk_peak_blocks: admInfoP0 ? admInfoP0.multi_chunk_peak : transientRuntime,
        decode1_peak_blocks: admInfoP0 ? admInfoP0.decode1_peak : steadyBpr,
        formula: "v4_sawtooth_safe: min(1+(usableN−T(p)−shared(p))/peak_held, (usableN−shared(p))/peak_held)",
      };
    } else {
      v4Ec = effectiveConcurrency(v4Kvsize, inputLen, outputLen, mns, hrs,
        { kvCacheSizeSource: v4KvsizeSrc, maxNumSeqsSource: mnsSource });
    }
    const blocksFitPerRank = (v4Ec.sweep && v4Ec.sweep.length && v4Ec.sweep[0].steady_blocks > 0)
      ? Math.max(0, Math.floor(v4Ec.sweep[0].raw_concurrency || 0))
      : 0;
    const decode1ConcV4 = (PS && v4Groups && ilW > 0)
      ? PS.evalAdmissionAndChunkPeak(v4Groups, ilW, 0, {
        inFlightCap, maxModelLen: maxModelLenV4, mnbts, draftSlots: draftSlotsV4,
        spec: specTok, asyncOn,
        runningDecodes: Math.max(0, (v4Ec.sweep && v4Ec.sweep.length ? v4Ec.sweep[0].effective_concurrency : 0) - 1),
      }).decode1_peak
      : (admInfoP0 ? admInfoP0.decode1_peak : steadyBpr);
    const v4PerReq = (inputLen + outputLen) * v4Layout.effective_bytes_per_token / GIB;
    return Object.assign({}, combo, {
      context_len: ctx,
      weight_per_npu_gb: roundN(mem.weightPerNpu, 4),
      weight_per_npu_source: mem.weightSrc,
      weight_per_rank_split: weightSplit || null,
      os_reserved_gb: roundN(mem.osRes, 4),
      gpu_memory_utilization: roundN(mem.util, 4),
      free_hbm_gb: roundN(mem.freeHbm, 4),
      vllm_budget_gb: roundN(mem.vllmBudget, 4),
      peak_activation_gb: roundN(mem.peakAct, 4),
      non_torch_gb: roundN(mem.nonTorch, 4),
      npu_graph_gb: roundN(mem.npuGraphGb, 4),
      budget_per_npu_gb: roundN(mem.budgetPerNpu, 4),
      available_kv_gb: roundN(mem.availableKvDp, 4),
      kv_bytes_per_token: v4Layout.effective_bytes_per_token,
      kv_bytes_source: "v4_structural_layered",
      per_request_kv_gb: roundN(v4PerReq, 6),
      max_concurrency_memory_linear: v4PerReq > 0 ? Math.trunc(Math.floor(mem.availableKvDp / v4PerReq)) * dp : 0,
      block_size: blockSize,
      bytes_per_block: poolBpb,
      num_blocks: numBlocks,
      num_blocks_per_request: nbpr,
      typical_num_blocks_per_request: nbprTyp,
      overhead_blocks: 0,
      per_request_blocks: nbpr,
      kv_pool_tokens: kvPoolTokens,
      max_concurrency_memory: Math.max(0, maxConc),
      max_concurrency_typical: Math.max(0, maxConcTyp),
      nbpr_vllm: nbprVllm,
      steady_blocks_per_request: steadyBpr,
      peak_held_blocks_per_request: v4LifeP0 ? v4LifeP0.peak_held : steadyBpr,
      start_held_blocks_per_request: v4LifeP0 ? v4LifeP0.start_held : steadyBpr,
      sawtooth_delta: v4LifeP0 ? v4LifeP0.sawtooth_delta : 0,
      peak_context_len: v4LifeP0 ? v4LifeP0.peak_context_len : (ilW + olW),
      transient_blocks_per_pool: transientPool,
      max_concurrent_batches: maxConcurrentBatches,
      transient_blocks_runtime: transientRuntime,
      multi_chunk_peak_blocks: admInfoP0 ? admInfoP0.multi_chunk_peak : transientRuntime,
      decode1_peak_blocks: admInfoP0 ? admInfoP0.decode1_peak : steadyBpr,
      decode1_peak_concurrent: decode1ConcV4,
      single_max_tokens: singleMaxInfoV4.max_tokens,
      single_max_detail: singleMaxInfoV4,
      max_concurrency_vllm: roundN(maxConcVllm, 4),
      peak_kv_cache_size: peakKvCacheSize,
      kv_cache_size: v4Kvsize,
      kv_cache_size_source: v4KvsizeSrc,
      effective_concurrency: dpScaleEffectiveConcurrency(v4Ec, dp, mns),
      pd_concurrency: (PS && v4Groups)
        ? PS.solvePDConcurrency(v4Groups, usableBlocksV4, {
          inputLen: ilW,
          outputLen: olW,
          dp: dp,
          maxModelLen: maxModelLenV4,
          mnbts: mnbts,
          draftSlots: draftSlotsV4,
          spec: specTok,
          asyncOn: asyncOn,
          inFlightCap: inFlightCap,
          needTruncate: true,
        })
        : null,
      v4_layout: {
        num_layers: v4Layout.num_layers,
        ratio_counts: v4Layout.ratio_counts,
        num_blocks_per_request: nbpr,
        typical_num_blocks_per_request: nbprTyp,
        nbpr_vllm: nbprVllm,
        steady_blocks_per_request: steadyBpr,
        transient_blocks_per_pool: transientPool,
        steady_dims: dget(v4Layout, "steady_dims", null),
        admission_length: dget(v4Layout, "admission_length", null),
        typical_length: dget(v4Layout, "typical_length", null),
        pool_bytes_per_block: poolBpb,
        layer_tuple_page_bytes: v4Layout.layer_tuple_page_bytes,
        num_layer_tuples: v4Layout.num_layer_tuples,
        sum_stride_bytes: v4Layout.sum_stride_bytes,
        unify_pad_factor: v4Layout.unify_pad_factor,
        in_flight_tokens: v4Layout.in_flight_tokens,
        block_size_resolved: blockSize,
      },
      mem_components: mem.memComponents,
      runtime_meta: {
        mns_per_rank: mns,
        max_num_batched_tokens: mnbts,
        blocks_fit_per_rank: blocksFitPerRank,
        kv_cache_dtype: opts.kvCacheDtype || "auto",
        async_scheduling: asyncOn,
        enable_sparse_li_c8: Boolean(opts.enableSparseLiC8),
        enable_sparse_sfa_c8: Boolean(opts.enableSparseSfaC8),
        classification: opts.archClass || null,
      },
    });
  }

  /** 统一求解器池模型后半段（single_group_full / linear_hybrid / swa_hybrid 共用，避免重复块池与并发装配）。 */
  function finalizeUniformPoolBranch(params) {
    const {
      combo, opts, ctx, mem, asyncDepth, mns, mnsSource, hrs,
      blockSize, bytesPerBlock, effectivePoolBytes, effectiveKvBpt, kvBptForPerReq,
      kvSource, alignFactor, overheadBlocks, overheadRt,
      numFullGroups, numSwGroups, swWin, hasSwaHybrid,
      needTruncate, prbMl, kvCacheSize, kvCacheSizeSource, maxConcVllm,
      nbprOverride, typicalNbprOverride, maxConcTypOverride, peakKvCacheSizeOverride,
      admissionLenOverride, ecFormula, extraFields, extraRuntimeMeta, mnbtsVal,
      specTok, asyncOn, inFlightCap,
    } = params;
    const dp = Math.trunc(combo.dp);
    const { inputLen, outputLen, weightSplit, maxModelLen } = opts;
    const lookaheadTok = computeLookahead(specTok);
    const inFlightTok = asyncOn ? (1 + specTok) : 0;
    const workloadLen = Math.trunc(inputLen) + Math.trunc(outputLen);
    const defaultPrb = hasSwaHybrid
      ? (numFullGroups * cdiv(workloadLen + lookaheadTok, blockSize)
        + numSwGroups * swaGroupHeld(workloadLen, blockSize, swWin, lookaheadTok, inFlightTok).held
        + overheadRt)
      : (cdiv(workloadLen + lookaheadTok, blockSize) + overheadRt);
    const perRequestBlocks = nbprOverride !== undefined ? nbprOverride : defaultPrb;
    const numBlocks = bytesPerBlock ? Math.floor(effectivePoolBytes / bytesPerBlock) : 0;
    const usableBlocks = numBlocks > 0 ? numBlocks - 1 : 0;
    const maxConc = perRequestBlocks > 0 ? Math.floor(usableBlocks / perRequestBlocks) * dp : 0;
    const kvPoolTokens = numBlocks * blockSize;

    const mmlInt = admissionLenOverride !== undefined
      ? admissionLenOverride
      : (maxModelLen ? Math.trunc(maxModelLen) : 0);
    let resolvedMaxConcVllm = maxConcVllm;
    let resolvedKvCacheSize = kvCacheSize;
    let resolvedKvCacheSizeSource = kvCacheSizeSource;
    let resolvedPrbMl = prbMl;
    if (resolvedPrbMl === undefined) {
      if (mmlInt && blockSize) {
        resolvedPrbMl = hasSwaHybrid
          ? (numFullGroups * cdiv(mmlInt, blockSize)
            + numSwGroups * swaAdmissionBlocks(mmlInt, blockSize, swWin, inFlightCap, mmlInt)
            + overheadBlocks)
          : (cdiv(mmlInt, blockSize) + overheadBlocks);
        resolvedMaxConcVllm = resolvedPrbMl ? roundN(numBlocks / resolvedPrbMl, 4) : null;
        resolvedKvCacheSize = resolvedMaxConcVllm ? Math.trunc(resolvedMaxConcVllm * mmlInt) : 0;
      } else {
        resolvedPrbMl = null;
        resolvedKvCacheSize = kvPoolTokens;
        resolvedKvCacheSizeSource = "kv_pool_tokens_fallback";
        resolvedMaxConcVllm = null;
      }
    }

    const PS = KVC.poolSolver || null;
    const groups = (PS && blockSize)
      ? PS.buildLinearOrSwaGroups(blockSize, numFullGroups, hasSwaHybrid ? numSwGroups : 0, swWin, overheadRt)
      : null;
    const singleMaxInfo = (PS && groups)
      ? PS.solveMaxSingleSeqLen(groups, usableBlocks, {
        maxModelLen: mmlInt,
        spec: specTok,
        asyncOn,
        inFlightCap,
        admOverheadDelta: Math.max(0, overheadBlocks - overheadRt),
      })
      : { max_tokens: mmlInt > 0 ? Math.min(kvPoolTokens, mmlInt) : kvPoolTokens };

    let ec;
    if (blockSize) {
      const sweep = buildLinearSweep(usableBlocks, blockSize, inputLen, outputLen, overheadRt, mns, hrs, {
        specTokens: specTok,
        asyncScheduling: opts.asyncScheduling,
        inFlightCap,
        maxNumBatchedTokens: mnbtsVal,
        maxModelLen: mmlInt,
        admOverhead: overheadBlocks,
        slidingWindow: hasSwaHybrid ? swWin : 0,
        numFullGroups,
        numSwGroups,
      });
      ec = {
        kv_cache_size: resolvedKvCacheSize,
        kv_cache_size_source: resolvedKvCacheSizeSource,
        max_num_seqs: mns,
        max_num_seqs_source: mnsSource,
        input_len: Math.trunc(inputLen || 0),
        output_len: Math.trunc(outputLen || 0),
        hit_rates: hrs.slice(),
        sweep: sweep,
        formula: ecFormula,
      };
    } else {
      ec = effectiveConcurrency(resolvedKvCacheSize, inputLen, outputLen, mns, hrs,
        { kvCacheSizeSource: resolvedKvCacheSizeSource, maxNumSeqsSource: mnsSource });
    }
    const perReq = (inputLen + outputLen) * kvBptForPerReq / GIB;
    const blocksFitPerRank = (ec.sweep && ec.sweep.length)
      ? Math.max(0, Math.floor(ec.sweep[0].raw_concurrency || 0))
      : 0;

    return Object.assign({}, combo, {
      context_len: ctx,
      weight_per_npu_gb: roundN(mem.weightPerNpu, 4),
      weight_per_rank_split: weightSplit || null,
      os_reserved_gb: roundN(mem.osRes, 4),
      gpu_memory_utilization: roundN(mem.util, 4),
      free_hbm_gb: roundN(mem.freeHbm, 4),
      vllm_budget_gb: roundN(mem.vllmBudget, 4),
      peak_activation_gb: roundN(mem.peakAct, 4),
      non_torch_gb: roundN(mem.nonTorch, 4),
      npu_graph_gb: roundN(mem.npuGraphGb, 4),
      budget_per_npu_gb: roundN(mem.budgetPerNpu, 4),
      available_kv_gb: roundN(mem.availableKvDp, 4),
      kv_bytes_per_token: effectiveKvBpt,
      kv_bytes_source: kvSource,
      max_concurrent_batches: asyncDepth,
      in_flight_tokens: asyncDepth * mnbtsVal,
      per_request_kv_gb: roundN(perReq, 6),
      max_concurrency_memory_linear: perReq > 0 ? Math.trunc(Math.floor(mem.availableKvDp / perReq)) * dp : 0,
      block_size: blockSize,
      bytes_per_block: bytesPerBlock,
      ...(alignFactor !== undefined ? { kv_page_alignment_factor: alignFactor } : {}),
      num_blocks: numBlocks,
      overhead_blocks: overheadBlocks,
      per_request_blocks: perRequestBlocks,
      ...(typicalNbprOverride !== undefined ? { typical_num_blocks_per_request: typicalNbprOverride } : {}),
      ...(nbprOverride !== undefined ? { num_blocks_per_request: nbprOverride } : {}),
      ...(maxConcTypOverride !== undefined ? { max_concurrency_typical: maxConcTypOverride } : {}),
      ...(peakKvCacheSizeOverride !== undefined ? { peak_kv_cache_size: peakKvCacheSizeOverride } : {}),
      kv_pool_tokens: kvPoolTokens,
      kv_cache_size: resolvedKvCacheSize,
      kv_cache_size_source: resolvedKvCacheSizeSource,
      single_max_tokens: singleMaxInfo.max_tokens,
      single_max_detail: singleMaxInfo,
      ...(resolvedPrbMl !== undefined && nbprOverride === undefined
        ? { per_request_blocks_at_max_model_len: resolvedPrbMl } : {}),
      max_concurrency_vllm: resolvedMaxConcVllm,
      effective_concurrency: dpScaleEffectiveConcurrency(ec, dp, mns),
      pd_concurrency: (PS && groups)
        ? PS.solvePDConcurrency(groups, usableBlocks, {
          inputLen: inputLen,
          outputLen: outputLen,
          dp: dp,
          maxModelLen: mmlInt,
          mnbts: mnbtsVal,
          draftSlots: 0,
          spec: specTok,
          asyncOn: asyncOn,
          inFlightCap: inFlightCap,
          admOverheadDelta: Math.max(0, overheadBlocks - overheadRt),
          needTruncate: Boolean(needTruncate),
        })
        : null,
      max_concurrency_memory: Math.max(0, maxConc),
      mem_components: mem.memComponents,
      ...(extraFields || {}),
      runtime_meta: Object.assign({
        mns_per_rank: mns,
        max_num_batched_tokens: mnbtsVal,
        blocks_fit_per_rank: blocksFitPerRank,
        kv_cache_dtype: opts.kvCacheDtype || "auto",
        async_scheduling: asyncOn,
        overhead_runtime: overheadRt,
        enable_sparse_li_c8: Boolean(opts.enableSparseLiC8),
        enable_sparse_sfa_c8: Boolean(opts.enableSparseSfaC8),
        classification: opts.archClass || null,
      }, extraRuntimeMeta || {}),
    });
  }

  /** KV 族 3：单组全量注意力族（Standard GQA / Pure MLA / DSA-MLA / MSA-GQA）。 */
  function evalSingleGroupFullBranch(combo, opts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs) {
    const { defaults, glmDsa, blockLayout, profile, runtimeSpecTokens } = opts;
    const dp = Math.trunc(combo.dp);
    const mnbtsVal = Math.trunc(dget(opts, "maxNumBatchedTokens", null)
      || dget(defaults, "v4_max_num_batched_tokens", 8192)) || 8192;
    const specTok = Math.max(0, Math.trunc(runtimeSpecTokens || 0));
    const asyncOn = opts.asyncScheduling === null || opts.asyncScheduling === undefined
      ? true : Boolean(opts.asyncScheduling);
    const inFlightCap = asyncDepth * mnbtsVal;

    // 3A. DSA-MLA（GLM-5.x / DeepSeek-V3.2 / Hy4-preview 等）
    if (glmDsa) {
      const sumPage = Math.trunc(glmDsa.sum_page_bytes_per_block) || 0;
      const blockSize = Math.trunc(glmDsa.block_size_resolved);
      const nbpr = Math.trunc(glmDsa.num_blocks_per_request) || 0;
      const nbprTyp = Math.trunc(dget(glmDsa, "typical_num_blocks_per_request", null) || nbpr) || 0;
      const mml = Math.trunc(dget(glmDsa, "admission_length", null) || opts.maxModelLen || 0);
      const numBlocks = sumPage ? Math.floor(mem.poolBytes / sumPage) : 0;
      const usableBlocksGlm = numBlocks > 0 ? numBlocks - 1 : 0;
      const maxConcVllm = nbpr ? (numBlocks / nbpr) : 0.0;
      const peakKvCacheSize = mml ? Math.trunc(maxConcVllm * mml) : 0;
      const kvPoolTokens = numBlocks * blockSize;
      const dsaKvsize = peakKvCacheSize || kvPoolTokens;
      const dsaKvsizeSrc = peakKvCacheSize ? "glm_dsa_peak_kv_cache_size" : "kv_pool_tokens_fallback";
      const maxConcTyp = nbprTyp ? Math.floor(usableBlocksGlm / nbprTyp) * dp : 0;
      const res = finalizeUniformPoolBranch({
        combo, opts, ctx, mem, asyncDepth, mns, mnsSource, hrs,
        blockSize, bytesPerBlock: sumPage, effectivePoolBytes: mem.poolBytes,
        effectiveKvBpt: glmDsa.effective_bytes_per_token,
        kvBptForPerReq: glmDsa.effective_bytes_per_token,
        kvSource: "glm_dsa_structural_layered",
        overheadBlocks: 0, overheadRt: 0,
        numFullGroups: 1, numSwGroups: 0, swWin: 0, hasSwaHybrid: false,
        needTruncate: false,
        prbMl: null,
        kvCacheSize: dsaKvsize,
        kvCacheSizeSource: dsaKvsizeSrc,
        maxConcVllm: roundN(maxConcVllm, 4),
        nbprOverride: nbpr,
        typicalNbprOverride: nbprTyp,
        maxConcTypOverride: Math.max(0, maxConcTyp),
        peakKvCacheSizeOverride: peakKvCacheSize,
        admissionLenOverride: mml,
        ecFormula: "glm_dsa_block: min((usableN−shared(p))/steady, 1+(usableN−adm−shared(p))/steady), cap mns",
        extraFields: {
          weight_per_npu_source: mem.weightSrc,
          glm_dsa_layout: {
            num_layers: glmDsa.num_layers,
            mtp_layers: glmDsa.mtp_layers,
            indexer_counts: glmDsa.indexer_counts,
            indexer_source: dget(glmDsa, "indexer_source", null),
            sum_page_bytes_per_block: sumPage,
            full_page_bytes: glmDsa.full_page_bytes,
            shared_page_bytes: glmDsa.shared_page_bytes,
            main_per_token_bytes: glmDsa.main_per_token_bytes,
            indexer_k_per_token_bytes: glmDsa.indexer_k_per_token_bytes,
            indexer_scale_per_token_bytes: glmDsa.indexer_scale_per_token_bytes,
            c8_mode: glmDsa.c8_mode,
            admission_length: dget(glmDsa, "admission_length", null),
            typical_length: dget(glmDsa, "typical_length", null),
            block_size_resolved: blockSize,
          },
        },
        mnbtsVal, specTok, asyncOn, inFlightCap,
      });
      // 保持 GLM-DSA 原有 runtime_meta 字段精简口径
      res.runtime_meta = {
        mns_per_rank: mns,
        max_num_batched_tokens: mnbtsVal,
        blocks_fit_per_rank: res.runtime_meta.blocks_fit_per_rank,
        kv_cache_dtype: opts.kvCacheDtype || "auto",
        enable_sparse_li_c8: Boolean(opts.enableSparseLiC8),
        enable_sparse_sfa_c8: Boolean(opts.enableSparseSfaC8),
        classification: opts.archClass || null,
      };
      return res;
    }

    // 3B. Standard GQA/MHA / Pure MLA / MSA-GQA
    const bl = blockLayout || {};
    const blockSize = Math.trunc(opts.launchBlockSize > 0
      ? opts.launchBlockSize : (dget(bl, "block_size", null) || 16));
    const baseDtypeB = parseFloat(dget(defaults, "kv_dtype_bytes_default", null) || 2) || 2;
    const kvDtypeB = KVC.common && KVC.common.kvDtypeBytes
      ? KVC.common.kvDtypeBytes(opts.kvCacheDtype, baseDtypeB) : baseDtypeB;
    const msaSparseLayers = Math.trunc(dget(profile, "msa_sparse_layers", null) || 0);
    const msaIdxDim = Math.trunc(dget(profile, "msa_index_head_dim", null) || 0);
    const msaIdxHeads = Math.trunc(dget(profile, "msa_index_num_key_heads", null) || 1);
    const msaIdxBptPerRank = (msaSparseLayers > 0 && msaIdxDim > 0)
      ? (msaSparseLayers * msaIdxHeads * msaIdxDim * kvDtypeB) : 0;
    const kvBptTotalRank = kvBptPerRank + msaIdxBptPerRank;
    const effectiveKvBpt = opts.kvBpt + msaIdxBptPerRank;
    const bytesPerBlock = kvBptTotalRank ? Math.round(blockSize * kvBptTotalRank) : 0;
    const overheadBlocks = Math.trunc(dget(bl, "overhead_blocks", null) || 0);
    const _rawOverheadRt = dget(bl, "overhead_blocks_runtime", null);
    const overheadRt = (_rawOverheadRt !== null && _rawOverheadRt !== undefined)
      ? Math.trunc(_rawOverheadRt) : overheadBlocks;

    return finalizeUniformPoolBranch({
      combo, opts, ctx, mem, asyncDepth, mns, mnsSource, hrs,
      blockSize, bytesPerBlock, effectivePoolBytes: mem.poolBytes,
      effectiveKvBpt, kvBptForPerReq: kvBptTotalRank,
      kvSource: (opts.kvSource || "") + (msaIdxBptPerRank > 0 ? `+msa_indexer(×${msaSparseLayers})` : ""),
      alignFactor: dget(bl, "kv_page_alignment_factor", null),
      overheadBlocks, overheadRt,
      numFullGroups: 1, numSwGroups: 0, swWin: 0, hasSwaHybrid: false,
      needTruncate: false,
      kvCacheSizeSource: "qwen35_admission",
      ecFormula: "legacy_block: min((usableN−shared(p))/steady, 1+(usableN−adm−shared(p))/steady), cap mns",
      extraRuntimeMeta: msaIdxBptPerRank > 0
        ? { msa_sparse_layers: msaSparseLayers, msa_index_bpt_per_rank: msaIdxBptPerRank } : {},
      mnbtsVal, specTok, asyncOn, inFlightCap,
    });
  }

  /** KV 族 4：Linear/Mamba/KDA + Full Attention 混合族（Qwen3-Next / Qwen3.5/3.6/3.8 / Kimi-K3 / Ling / Ring）。 */
  function evalLinearHybridBranch(combo, opts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs) {
    const { defaults, blockLayout, profile, runtimeSpecTokens } = opts;
    const tp = Math.trunc(combo.tp);
    const mnbtsVal = Math.trunc(dget(opts, "maxNumBatchedTokens", null)
      || dget(defaults, "v4_max_num_batched_tokens", 8192)) || 8192;
    const specTok = Math.max(0, Math.trunc(runtimeSpecTokens || 0));
    const asyncOn = opts.asyncScheduling === null || opts.asyncScheduling === undefined
      ? true : Boolean(opts.asyncScheduling);
    const inFlightCap = asyncDepth * mnbtsVal;

    let bl = blockLayout || {};
    let blockSize = Math.trunc((!dget(bl, "has_linear_attention", null) && opts.launchBlockSize > 0)
      ? opts.launchBlockSize : (dget(bl, "block_size", null) || 16));
    let align = dget(bl, "kv_page_alignment_factor", null);
    let rankBpt = kvBptPerRank;
    if (dget(bl, "has_linear_attention", null)) {
      const [derivedBs, bsSrc, align_] = resolveHybridBlockSize(
        profile || {}, tp, defaults, runtimeSpecTokens, opts.kvCacheDtype, {
          launchBlockSize: opts.launchBlockSize,
          mambaCacheMode: dget(bl, "mamba_cache_mode", null),
          mambaChunkSize: dget(profile, "mamba_chunk_size", null),
        });
      if (derivedBs) {
        blockSize = derivedBs;
        bl = Object.assign({}, bl, { block_size: blockSize, block_size_source: bsSrc });
      }
      align = align_;
      if (align === null || align === undefined) {
        align = parseFloat(dget(defaults, "kv_page_alignment_factor", null) || 1.0);
      }
      rankBpt *= align;
    }
    const bytesPerBlock = rankBpt ? Math.round(blockSize * rankBpt) : 0;
    const overheadBlocks = Math.trunc(dget(bl, "overhead_blocks", null) || 0);
    const _rawOverheadRt = dget(bl, "overhead_blocks_runtime", null);
    const overheadRt = (_rawOverheadRt !== null && _rawOverheadRt !== undefined)
      ? Math.trunc(_rawOverheadRt) : overheadBlocks;

    return finalizeUniformPoolBranch({
      combo, opts, ctx, mem, asyncDepth, mns, mnsSource, hrs,
      blockSize, bytesPerBlock, effectivePoolBytes: mem.poolBytes,
      effectiveKvBpt: opts.kvBpt, kvBptForPerReq: rankBpt,
      kvSource: opts.kvSource || "",
      alignFactor: align,
      overheadBlocks, overheadRt,
      numFullGroups: 1, numSwGroups: 0, swWin: 0, hasSwaHybrid: false,
      needTruncate: true,
      kvCacheSizeSource: "qwen35_admission",
      ecFormula: "legacy_block: min((usableN−shared(p))/steady, 1+(usableN−adm−shared(p))/steady), cap mns",
      mnbtsVal, specTok, asyncOn, inFlightCap,
    });
  }

  /** KV 族 5：SWA + Full Attention 滑窗混合族（Step-3.5 / Step-3.7 / Step-5）。 */
  function evalSwaHybridBranch(combo, opts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs) {
    const { defaults, blockLayout, profile, runtimeSpecTokens, maxModelLen, inputLen, outputLen } = opts;
    const bl = blockLayout || {};
    const blockSize = Math.trunc(opts.launchBlockSize > 0
      ? opts.launchBlockSize : (dget(bl, "block_size", null) || 16));
    const overheadBlocks = Math.trunc(dget(bl, "overhead_blocks", null) || 0);
    const _rawOverheadRt = dget(bl, "overhead_blocks_runtime", null);
    const overheadRt = (_rawOverheadRt !== null && _rawOverheadRt !== undefined)
      ? Math.trunc(_rawOverheadRt) : overheadBlocks;
    const mnbtsVal = Math.trunc(dget(opts, "maxNumBatchedTokens", null)
      || dget(defaults, "v4_max_num_batched_tokens", 8192)) || 8192;
    const specTok = Math.max(0, Math.trunc(runtimeSpecTokens || 0));
    const asyncOn = opts.asyncScheduling === null || opts.asyncScheduling === undefined
      ? true : Boolean(opts.asyncScheduling);
    const lookaheadTok = computeLookahead(specTok);
    const inFlightTok = asyncOn ? (1 + specTok) : 0;
    const inFlightCap = asyncDepth * mnbtsVal;

    const swWin = Math.trunc(dget(profile, "sliding_window", null) || 0);
    const swMain = Math.trunc(dget(profile, "sliding_attention_layers", null) || 0);
    const fullMain = Math.trunc(dget(profile, "full_attention_layers", null) || 0);
    const mtpAll = Math.trunc(dget(profile, "mtp_num_layers", null) || 0);
    const mtpSw = Math.trunc(dget(profile, "mtp_sliding_layers", null) || 0);
    const mtpFull = Math.max(0, mtpAll - mtpSw);
    const swLayersEff = swMain + (specTok > 0 ? mtpSw : 0);
    const fullLayersEff = fullMain + (specTok > 0 ? mtpFull : 0);
    const hasSwaHybrid = swMain > 0 && fullLayersEff > 0 && swWin > 0;
    if (!hasSwaHybrid) {
      return evalSingleGroupFullBranch(combo, opts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs);
    }

    const step5ProxyDim = Math.trunc(dget(profile, "step5_summary_proxy_dim", null) || 0);
    const step5Stride = Math.trunc(dget(profile, "step5_summary_stride", null) || 8);
    // Step-5 FP8 index summary: 每个 full_attention 层每 stride(8) token 存 proxy_dim(256) × 1B（TP 间复制）
    const step5SummaryBptPerFullLayer = (step5ProxyDim > 0 && step5Stride > 0)
      ? (step5ProxyDim / step5Stride) : 0;
    const step5SummaryTotalBpt = fullLayersEff * step5SummaryBptPerFullLayer;

    const [gs] = KVC.profile.computeHybridLayout(fullLayersEff, swLayersEff);
    const swaGroupSize = gs || fullLayersEff;
    const numFullGroups = cdiv(fullLayersEff, swaGroupSize);
    const numSwGroups = cdiv(swLayersEff, swaGroupSize);
    const totalEffLayers = fullLayersEff + swLayersEff;
    const perLayerBptRank = totalEffLayers > 0 ? (kvBptPerRank / totalEffLayers) : 0;
    const perLayerBptAll = totalEffLayers > 0 ? (opts.kvBpt / totalEffLayers) : 0;
    const swaGroupPageBytes = perLayerBptRank ? Math.round(blockSize * swaGroupSize * perLayerBptRank) : 0;
    const fullGroupPageBytes = perLayerBptRank
      ? Math.round(blockSize * (Math.min(fullLayersEff, swaGroupSize) * (perLayerBptRank + step5SummaryBptPerFullLayer)))
      : 0;
    const bytesPerBlock = Math.max(swaGroupPageBytes, fullGroupPageBytes);
    // 有效长上下文每 token KV（仅 full 层 + Step-5 FP8 summary；SWA 层受窗口封顶，不随上下文线性增长）
    const effectiveKvBpt = Math.round(fullLayersEff * perLayerBptAll + step5SummaryTotalBpt);

    // vllm_ascend/worker/worker.py:724-760:
    //   V1 仅对 step3p5/step3p7（或 V2 runner）开启跨组共享 backing memory；
    //   其余 SWA+Full 多组架构按 scale = max(group_pages) / sum(group_pages) 折减可用 KV 预算。
    const mtLeg = String(dget(profile, "model_type", null) || "").toLowerCase();
    const isSharedBacking = (mtLeg === "step3p5" || mtLeg === "step3p7" || Boolean(opts.useV2ModelRunner));
    const sumGroupPages = numFullGroups * fullGroupPageBytes + numSwGroups * swaGroupPageBytes;
    let effectivePoolBytes = mem.poolBytes;
    let kvBackingMode = "shared_backing";
    let kvBudgetScale = 1.0;
    if (!isSharedBacking && bytesPerBlock > 0 && sumGroupPages > bytesPerBlock) {
      kvBudgetScale = bytesPerBlock / sumGroupPages;
      effectivePoolBytes = Math.floor(mem.poolBytes * kvBudgetScale);
      kvBackingMode = "v1_per_layer_scaled";
    }
    const workloadLen = Math.trunc(inputLen) + Math.trunc(outputLen);
    return finalizeUniformPoolBranch({
      combo, opts, ctx, mem, asyncDepth, mns, mnsSource, hrs,
      blockSize, bytesPerBlock, effectivePoolBytes,
      effectiveKvBpt, kvBptForPerReq: kvBptPerRank,
      kvSource: (opts.kvSource || "") + (step5SummaryTotalBpt > 0 ? `+step5_fp8_summary(×${fullLayersEff})` : ""),
      alignFactor: dget(bl, "kv_page_alignment_factor", null),
      overheadBlocks, overheadRt,
      numFullGroups, numSwGroups, swWin, hasSwaHybrid: true,
      needTruncate: false,
      kvCacheSizeSource: "swa_hybrid_admission",
      ecFormula: "swa_hybrid_block: min((usableN−shared(p))/held, 1+(usableN−adm−shared(p))/held), cap mns",
      extraFields: { all_layers_kv_bytes_per_token: opts.kvBpt },
      extraRuntimeMeta: {
        ...(step5SummaryTotalBpt > 0 ? { step5_summary_bpt_per_rank: step5SummaryTotalBpt } : {}),
        sliding_window: {
          window: swWin,
          group_size: swaGroupSize,
          full_layers: fullLayersEff,
          sliding_layers: swLayersEff,
          full_groups: numFullGroups,
          sliding_groups: numSwGroups,
          kv_backing_mode: kvBackingMode,
          kv_budget_scale: roundN(kvBudgetScale, 4),
          swa_held_per_group: swaGroupHeld(workloadLen, blockSize, swWin, lookaheadTok, inFlightTok).held,
          swa_adm_per_group: swaAdmissionBlocks(Math.max(1, Math.trunc(inputLen || 0)), blockSize, swWin, inFlightCap, maxModelLen ? Math.trunc(maxModelLen) : 0),
        },
      },
      mnbtsVal, specTok, asyncOn, inFlightCap,
    });
  }

  /** 单组合评估。按正交 5 大 KV 架构族分发：
   *    1. v41_cross_layer  2. v4_compressed  3. swa_hybrid  4. linear_hybrid  5. single_group_full */
  function evaluateCombo(combo, opts) {
    const tp = Math.trunc(combo.tp);
    const contextLen = opts.contextLen !== undefined ? opts.contextLen : null;
    const inputLen = opts.inputLen, outputLen = opts.outputLen;
    const defaults = opts.defaults;
    const v4Layout = opts.v4Layout || null;
    const v41Layout = opts.v41Layout || null;
    const glmDsa = opts.glmDsa || null;
    const runtimeSpecTokens = opts.runtimeSpecTokens || 0;
    const profile = opts.profile || null;
    const pipelineParallelSize = opts.pipelineParallelSize !== undefined ? opts.pipelineParallelSize : null;
    const asyncDepth = resolveAsyncDepth(
      profile, opts.deviceType, opts.asyncScheduling, opts.useV2ModelRunner, pipelineParallelSize);
    const maxNumSeqs = opts.maxNumSeqs !== undefined ? opts.maxNumSeqs : null;
    const ctx = contextLen !== null ? contextLen : (inputLen + outputLen);

    // GQA TP 分片 / MLA 复制例外
    const kvHeads = Math.trunc(opts.numKeyValueHeads || 0);
    const isMla = Boolean(profile && dget(profile, "attention_type", null) === "mla");
    let kvBptPerRank = opts.kvBpt;
    if (!isMla && kvHeads) {
      const kvhPerRank = Math.max(1, Math.floor(kvHeads / tp));
      const kvShard = kvHeads / kvhPerRank;
      kvBptPerRank = opts.kvBpt / kvShard;
    }

    const mnsSource = opts.maxNumSeqsSource;
    const mns = Math.max(1, Math.trunc(maxNumSeqs
      || dget(defaults, "max_num_seqs_default", null) || 64));
    const hrs = (opts.hitRates && opts.hitRates.length)
      ? opts.hitRates.slice()
      : (dget(defaults, "prefix_cache_hit_rates", null) || [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).slice();

    const mem = resolveMemComponents(combo, opts, profile, defaults, mns);
    const archClass = classifyArchitecture ? classifyArchitecture(profile || {}) : null;
    const branchOpts = Object.assign({}, opts, { archClass });

    const kvFamily = v41Layout ? "v41_cross_layer"
      : (v4Layout ? "v4_compressed"
        : (glmDsa ? "single_group_full"
          : (archClass ? archClass.kv_family : "single_group_full")));

    if (kvFamily === "v41_cross_layer" && v41Layout) {
      return evalV41Branch(combo, branchOpts, ctx, mem, v41Layout, asyncDepth, mns, mnsSource, hrs);
    }
    if (kvFamily === "v4_compressed" && v4Layout) {
      return evalV4Branch(combo, branchOpts, ctx, mem, v4Layout, defaults, asyncDepth, mns, mnsSource, hrs);
    }
    if (kvFamily === "swa_hybrid") {
      return evalSwaHybridBranch(combo, branchOpts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs);
    }
    if (kvFamily === "linear_hybrid") {
      return evalLinearHybridBranch(combo, branchOpts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs);
    }
    return evalSingleGroupFullBranch(combo, branchOpts, ctx, mem, kvBptPerRank, asyncDepth, mns, mnsSource, hrs);
  }

  /** 编排器。parallel/opts 与 Python 同名(驼峰参数名)。 */
  function evaluateFromParallelJson(parallel, defaults, opts) {
    if (defaults === undefined || defaults === null) defaults = loadMemoryDefaults();
    if (opts === undefined) opts = {};
    const contextLen = "contextLen" in opts ? opts.contextLen : null;
    const maxModelLenArg = "maxModelLen" in opts ? opts.maxModelLen : null;
    const maxNumSeqsArg = "maxNumSeqs" in opts ? opts.maxNumSeqs : null;
    const maxNumBatchedTokens = "maxNumBatchedTokens" in opts ? opts.maxNumBatchedTokens : null;
    const numSpeculativeTokens = "numSpeculativeTokens" in opts ? opts.numSpeculativeTokens : null;
    const gpuMemoryUtilization = "gpuMemoryUtilization" in opts ? opts.gpuMemoryUtilization : null;
    const enableSparseSfaC8 = opts.enableSparseSfaC8 || false;
    const enableSparseLiC8 = opts.enableSparseLiC8 || false;
    const asyncScheduling = "asyncScheduling" in opts ? opts.asyncScheduling : null;
    const pipelineParallelSize = "pipelineParallelSize" in opts ? opts.pipelineParallelSize : null;
    const enablePrefixCaching = "enablePrefixCaching" in opts ? opts.enablePrefixCaching : null;

    const deviceType = String(dget(parallel, "device_type", null) || "").toLowerCase();
    const deviceHbmKey_ = resolveDeviceHbmKey(deviceType) || deviceType;
    const deviceHbm = Object.prototype.hasOwnProperty.call(DEVICE_HBM_GB, deviceHbmKey_)
      ? DEVICE_HBM_GB[deviceHbmKey_] : null;
    if (deviceHbm !== null || gpuMemoryUtilization !== null || deviceHbmKey_) {
      defaults = Object.assign({}, defaults);
      if (deviceHbm !== null) defaults.npu_hbm_gb = deviceHbm;
      if (gpuMemoryUtilization !== null) defaults.gpu_memory_utilization = parseFloat(gpuMemoryUtilization);
      defaults.device_hbm_key = deviceHbmKey_;
      // 设备级系统保留(每 die):950DT 96 GiB 模组的 vLLM 可见 HBM 是 91.75 GiB,
      // 即 OS 预留 4.25 GiB。预算链仍按名义链 (HBM − os_reserved) × util 展示,
      // 不把可见值当作设备总显存。
      const osByDev = deviceMapLookup(defaults, "os_reserved_gb_by_device");
      if (osByDev !== null && osByDev !== undefined) {
        defaults.os_reserved_gb = parseFloat(osByDev);
      }
    }

    // 表单「芯片显存」覆盖:显式值优先于设备表默认;未传则保持设备表。
    const hbmOverride = dget(parallel, "npu_hbm_override_gb", null);
    if (hbmOverride !== null && hbmOverride !== undefined
        && Number.isFinite(Number(hbmOverride)) && Number(hbmOverride) > 0) {
      defaults = Object.assign({}, defaults);
      defaults.npu_hbm_gb = Number(hbmOverride);
    }

    const profile = dget(parallel, "profile", null) || {};

    // peak activation / non-torch 的结构估算入参:优先用调用方显式给的三维
    // (UI 从模型 config 取,含 num_experts_per_tok 这类 profile 不带的字段),
    // 缺省回退 profile。
    const _dimsIn = dget(parallel, "mem_model_dims", null)
      || (opts && opts.memModelDims) || {};
    const memModelDims = {
      hidden: Math.trunc(_dimsIn.hidden || dget(profile, "hidden_size", null) || 0),
      topk: Math.trunc(_dimsIn.topk || dget(profile, "num_experts_per_tok", null)
        || dget(profile, "moe_topk", null) || dget(profile, "num_experts_per_token", null)
        || dget(profile, "moe_top_k", null) || 0),
      nExp: Math.trunc(_dimsIn.nExp || dget(profile, "n_routed_experts", null)
        || dget(profile, "num_experts", null) || dget(profile, "num_local_experts", null)
        || dget(profile, "moe_num_experts", null) || 0),
      maxBS: Math.trunc(_dimsIn.maxBS || 0),
      ...(_dimsIn.intermediateSize !== undefined ? { intermediateSize: Math.trunc(_dimsIn.intermediateSize) } : {}),
      ...(_dimsIn.isVL !== undefined ? { isVL: Boolean(_dimsIn.isVL) } : {}),
      ...(_dimsIn.visionHidden !== undefined ? { visionHidden: Math.trunc(_dimsIn.visionHidden) } : {}),
      ...(_dimsIn.visionInter !== undefined ? { visionInter: Math.trunc(_dimsIn.visionInter) } : {}),
      ...(_dimsIn.visionHeads !== undefined ? { visionHeads: Math.trunc(_dimsIn.visionHeads) } : {}),
      ...(_dimsIn.visionTokens !== undefined ? { visionTokens: Math.trunc(_dimsIn.visionTokens) } : {}),
    };
    const rawModelConfig = dget(parallel, "model_config", null) || (opts && opts.rawModelConfig) || null;
    let runtimeSpec, specSource;
    if (numSpeculativeTokens !== null && numSpeculativeTokens !== undefined) {
      runtimeSpec = Math.trunc(numSpeculativeTokens);
      specSource = "cli_arg(--speculative-config)";
    } else if (dget(profile, "runtime_spec_tokens", null) !== null
        && dget(profile, "runtime_spec_tokens", null) !== undefined) {
      runtimeSpec = Math.trunc(dget(profile, "runtime_spec_tokens", null) || 0);
      specSource = "parallel_strategies_profile(find-stage)";
    } else {
      runtimeSpec = Math.trunc(dget(defaults, "mtp_num_speculative_tokens", null) !== null
        ? (defaults.mtp_num_speculative_tokens || 3) : 3);
      specSource = "memory_defaults_default";
    }
    const model = dget(parallel, "model", null) || "";
    const weightGb = parseFloat(dget(profile, "weight_gb", null) || 0);
    const inputLen = Math.trunc(dget(parallel, "input_len", null) || 0);
    // 手动指定的 KV Cache Memory(每卡/rank,GiB);空 = 走预算链
    const kvCacheMemoryGb = dget(parallel, "kv_cache_memory_gb", null);
    // 模型目录的权重仓库总量(GiB,全模型);空=不覆盖
    const weightFullGb = dget(parallel, "weight_full_gb", null);
    // KV 缓存精度:auto / fp8 / bf16。V4 用它选 DSV4 页表(A5 压缩表 vs A5_BF16 表);
    // 非 V4 分支只作为展示,不影响页大小。
    const kvCacheDtype = dget(parallel, "kv_cache_dtype", null)
      || dget(defaults, "kv_cache_dtype", null) || "auto";
    // experts 量化:显式设置优先;不设置 = 与 quantization 相同(不再从 config 隐式取)。
    const expertDtype = dget(parallel, "expert_dtype", null)
      || dget(defaults, "expert_dtype", null) || null;
    // DSA CP(vLLM additional-config enable_dsa_cp):开=wq_b 复制(默认),关=wq_b ÷TP
    const dsaCpRaw = dget(parallel, "enable_dsa_cp", null);
    const enableDsaCp = (dsaCpRaw === null || dsaCpRaw === undefined) ? true : Boolean(dsaCpRaw);
    const outputLen = Math.trunc(dget(parallel, "output_len", null) || 0);
    // kv_cache_dtype 对所有模型生效(fp8 时 KV 元素字节减半),不只是 V4。
    const kvRes = kvBytesPerToken(profile, model, defaults, runtimeSpec, kvCacheDtype);
    const kvBpt = kvRes.bpt, kvSource = kvRes.source;

    const prefixOn = enablePrefixCaching === null ? true : Boolean(enablePrefixCaching);
    const v4LaunchBs = dget(parallel, "launch_block_size", null);
    const blockDefaults = (v4LaunchBs && Math.trunc(v4LaunchBs) > 0)
      ? Object.assign({}, defaults, { kv_block_size: Math.trunc(v4LaunchBs) })
      : defaults;
    const blockLayout = resolveBlockLayout(profile, defaults, runtimeSpec, prefixOn);

    const seqLen = (inputLen && outputLen) ? (inputLen + outputLen) : (contextLen || 0);
    const maxPos = Math.trunc(dget(profile, "max_position_embeddings", null) || 0);
    const v4MaxModelLen = Math.trunc(maxPos || seqLen || 0);
    const resolvedMaxModelLen = Math.trunc(maxModelLenArg || v4MaxModelLen || 0);
    const resolvedMaxNumSeqs = Math.trunc(maxNumSeqsArg
      || dget(defaults, "max_num_seqs_default", null) || 64);
    const mnsSource = (maxNumSeqsArg !== null && maxNumSeqsArg !== undefined)
      ? "cli_arg" : "memory_defaults_default";
    const hitRates = (dget(defaults, "prefix_cache_hit_rates", null)
      || [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).slice();
    // async scheduling 决定在飞批次深度(max_concurrent_batches):
    //   V2 → pp+1; V1 → pp<=1?2:pp; async 关 → pp。
    //   vllm-ascend 默认 False(V1),仅 A5 DeepSeek V4.1 强制 V2 (platform.py:952-958)。
    const useV2Arg = ("useV2ModelRunner" in opts && opts.useV2ModelRunner !== undefined && opts.useV2ModelRunner !== null)
      ? opts.useV2ModelRunner : dget(parallel, "use_v2_model_runner", null);
    const useV2ForBatches = (useV2Arg !== null && useV2Arg !== undefined)
      ? Boolean(useV2Arg)
      : (isV41(profile) && normalizeDeviceFamily(deviceType) === "A5");
    const asyncOnAll = asyncScheduling === null || asyncScheduling === undefined
      ? true : Boolean(asyncScheduling);
    const ppx = Math.max(1, Math.trunc(pipelineParallelSize || 1));
    const asyncDepthAll = asyncOnAll
      ? (useV2ForBatches ? ppx + 1 : (ppx <= 1 ? 2 : ppx))
      : ppx;
    const specMethodParallel = dget(parallel, "spec_method", null);
    const enableEpParallel = dget(parallel, "enable_expert_parallel", null);
    const v41Layout = isV41(profile) ? v41kvLayout(profile, defaults, v4LaunchBs, seqLen, {
      maxNumBatchedTokens: maxNumBatchedTokens,
      maxModelLen: resolvedMaxModelLen,
      runtimeSpecTokens: runtimeSpec,
      promptTokens: inputLen,
      outputTokens: outputLen,
      // KV 缓存精度与硬件能力:A5 且 auto/fp8 → A5 packed 页;A2/A3 或 bf16 → 非 packed
      deviceFamily: normalizeDeviceFamily(deviceType),
      kvCacheDtype: kvCacheDtype,
      asyncDepth: asyncDepthAll,
      asyncScheduling: asyncOnAll,
      specMethod: specMethodParallel,
    }) : null;
    const v4Layout = v41Layout ? null : v4kvLayout(profile, defaults, v4LaunchBs, seqLen, {
      maxNumBatchedTokens: maxNumBatchedTokens,
      maxModelLen: resolvedMaxModelLen,
      runtimeSpecTokens: runtimeSpec,
      deviceFamily: normalizeDeviceFamily(deviceType),
      kvCacheDtype: kvCacheDtype,
      asyncDepth: asyncDepthAll,
      asyncScheduling: asyncOnAll,
    });
    const glmDsa = glmDsaLayout(profile, blockDefaults, dget(blockDefaults, "kv_block_size", null) || blockLayout.block_size, seqLen, {
      maxModelLen: resolvedMaxModelLen,
      runtimeSpecTokens: runtimeSpec,
      enableSparseSfaC8: enableSparseSfaC8,
      enableSparseLiC8: enableSparseLiC8,
      deviceFamily: normalizeDeviceFamily(deviceType),
      kvCacheDtype: kvCacheDtype,
    });

    const results = [];
    // 家族级 peak activation 校准(peak_activation_by_family)已删除:
    // peak activation / non-torch 一律由 evaluateCombo 内调 KVC.memModel 结构估算。
    const peakActivationOverride = null;

    function buildComboOpts(stageProfile, stageKv, stageBl, stageV4, stageV41, stageGlm, epWeight, epSrc) {
      return {
        weightGb: dget(stageProfile, "weight_gb", weightGb),
        kvSource: stageKv.source,
        kvBpt: stageKv.bpt,
        launchBlockSize: v4LaunchBs,
        inputLen: inputLen,
        outputLen: outputLen,
        kvCacheMemoryGb: kvCacheMemoryGb,
        defaults: defaults,
        contextLen: contextLen,
        blockLayout: stageBl,
        v4Layout: stageV4,
        v41Layout: stageV41,
        glmDsa: stageGlm,
        maxModelLen: resolvedMaxModelLen,
        maxNumSeqs: resolvedMaxNumSeqs,
        maxNumBatchedTokens: maxNumBatchedTokens,
        hitRates: hitRates,
        maxNumSeqsSource: mnsSource,
        weightPerNpuOverride: epWeight,
        weightPerNpuSource: epSrc,
        weightSplit: null,
        weightFullGb: weightFullGb,
        numKeyValueHeads: dget(stageProfile, "num_key_value_heads", null),
        profile: stageProfile,
        runtimeSpecTokens: runtimeSpec,
        quantization: dget(parallel, "quantization", null) || "",
        kvCacheDtype: kvCacheDtype,
        useV2ModelRunner: useV2ForBatches,
        enableExpertParallel: enableEpParallel !== null ? Boolean(enableEpParallel) : Boolean(profile && profile.is_moe),
        expertDtype: expertDtype,
        enableDsaCp: enableDsaCp,
        enableSparseSfaC8: enableSparseSfaC8,
        enableSparseLiC8: enableSparseLiC8,
        specMethod: specMethodParallel,
        peakActivationOverride: peakActivationOverride,
        asyncScheduling: asyncScheduling,
        pipelineParallelSize: pipelineParallelSize,
        deviceType: deviceType,
        memModelDims: memModelDims,
        rawModelConfig: rawModelConfig,
      };
    }

    for (const combo of (dget(parallel, "combinations", null) || [])) {
      // ---- PP 分stage:切片视图 → 每 stage 全链路评估 → 瓶颈聚合 ----
      const pp = Math.trunc(dget(combo, "pp", null)
        || dget(parallel, "pipeline_parallel_size", null) || 1);
      if (pp > 1) {
        const totalLayers = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
        const partition = KVC.pp.resolvePartition(
          dget(parallel, "pp_layer_partition", null), totalLayers, pp);
        const views = KVC.pp.stageViews(profile, partition);
        const ckptWeightAll = parseFloat(dget(parallel, "checkpoint_weight_gb_per_npu", null));
        const hasCkptAll = Number.isFinite(ckptWeightAll) && ckptWeightAll > 0;
        const stageWeightsOverride = Array.isArray(dget(parallel, "pp_stage_weights_gb", null))
          ? parallel.pp_stage_weights_gb : null;
        if (!hasCkptAll && !stageWeightsOverride) {
          throw new Error(
            "无法计算每卡权重：未取得 checkpoint 实读值。"
            + "请等待左上角「权重清单」加载完成（会从 ModelScope 拉取 safetensors header 求和），"
            + "或确认该模型的权重仓库可访问。");
        }
        // 计算各 stage 从 checkpoint 总每卡权重按层数(+emb/lm/mtp)比例分摊的权重
        let stageCkptWeights = null;
        if (hasCkptAll) {
          const tpC = Math.max(1, Math.trunc(dget(combo, "tp", null) || 1));
          const hidC = Math.trunc(dget(profile, "hidden_size", null) || 0);
          const vocC = Math.trunc(dget(profile, "vocab_size", null) || 0);
          const embUnitGb = (hidC && vocC) ? (vocC * hidC * 2 / tpC / GIB) : 0;
          const totalMtpL = views.reduce((a, v) => a + Math.trunc(v._pp_stage.mtp_layers || 0), 0);
          const totalMainL = views.reduce((a, v) => a + Math.max(0, v._pp_stage.end - v._pp_stage.start), 0);
          const totalWeightedL = Math.max(1, totalMainL + totalMtpL);
          const rawEmbTotal = views.reduce((a, v) => a
            + (v._pp_stage.has_emb ? embUnitGb : 0) + (v._pp_stage.has_lm_head ? embUnitGb : 0), 0);
          const clampedEmbTotal = Math.min(ckptWeightAll * 0.5, rawEmbTotal);
          const embScale = rawEmbTotal > 0 ? clampedEmbTotal / rawEmbTotal : 0;
          const bodyGb = Math.max(0, ckptWeightAll - clampedEmbTotal);
          stageCkptWeights = views.map((v) => {
            const st = v._pp_stage;
            const stL = Math.max(0, st.end - st.start) + Math.trunc(st.mtp_layers || 0);
            const embPart = ((st.has_emb ? embUnitGb : 0) + (st.has_lm_head ? embUnitGb : 0)) * embScale;
            return embPart + bodyGb * (stL / totalWeightedL);
          });
        }
        // V4.1 PP tuple 切片（若每个 stage 都有 kv_source_layer_ids）
        const v41KvSrc = v41Layout ? dget(profile, "kv_source_layer_ids", null) : null;
        const v41IdxSrc = v41Layout ? dget(profile, "index_source_layer_ids", null) : null;
        const v41CandSrc = v41Layout ? dget(profile, "candidate_source_layer_id", null) : null;
        const v41AllStagesHaveKvSrc = Array.isArray(v41KvSrc) && v41KvSrc.length > 0
          && views.every((v) => v41KvSrc.some((id) => id >= v._pp_stage.start && id < v._pp_stage.end));
        const stageResults = [];
        for (let vi = 0; vi < views.length; vi++) {
          const view = views[vi];
          const st = view._pp_stage;
          let sEpWeight, sEpSrc;
          if (stageWeightsOverride && Number.isFinite(Number(stageWeightsOverride[vi]))) {
            sEpWeight = Number(stageWeightsOverride[vi]);
            sEpSrc = "pp_stage_weights_override";
          } else {
            sEpWeight = stageCkptWeights[vi];
            sEpSrc = "checkpoint_actual_stage_scaled";
          }
          if (v41AllStagesHaveKvSrc) {
            // 平移到 stage 内局部层索引(0..layers-1),匹配 slice 后的 compress_ratios
            view.kv_source_layer_ids = v41KvSrc
              .filter((id) => id >= st.start && id < st.end)
              .map((id) => id - st.start);
            if (Array.isArray(v41IdxSrc)) {
              view.index_source_layer_ids = v41IdxSrc
                .filter((id) => id >= st.start && id < st.end)
                .map((id) => id - st.start);
            }
            if (v41CandSrc !== null && v41CandSrc !== undefined) {
              const cid = Math.trunc(v41CandSrc);
              view.candidate_source_layer_id = (cid >= st.start && cid < st.end) ? (cid - st.start) : null;
            }
          }
          const sKv = kvBytesPerToken(view, model, defaults, runtimeSpec, kvCacheDtype);
          const sBl = resolveBlockLayout(view, defaults, runtimeSpec, prefixOn);
          const sV41 = v41Layout ? v41kvLayout(view, defaults, v4LaunchBs, seqLen, {
            maxNumBatchedTokens: maxNumBatchedTokens,
            maxModelLen: resolvedMaxModelLen,
            runtimeSpecTokens: runtimeSpec,
            promptTokens: inputLen,
            outputTokens: outputLen,
            deviceFamily: normalizeDeviceFamily(deviceType),
            kvCacheDtype: kvCacheDtype,
            asyncDepth: asyncDepthAll,
            asyncScheduling: asyncOnAll,
            specMethod: specMethodParallel,
          }) : null;
          const sV4 = v4Layout ? v4kvLayout(view, defaults, v4LaunchBs, seqLen, {
            maxNumBatchedTokens: maxNumBatchedTokens,
            maxModelLen: resolvedMaxModelLen,
            runtimeSpecTokens: runtimeSpec,
            deviceFamily: normalizeDeviceFamily(deviceType),
            kvCacheDtype: kvCacheDtype,
            asyncDepth: asyncDepthAll,
            asyncScheduling: asyncOnAll,
          }) : null;
          const sGlm = glmDsa ? glmDsaLayout(view, blockDefaults, dget(blockDefaults, "kv_block_size", null) || sBl.block_size, seqLen, {
            maxModelLen: resolvedMaxModelLen,
            runtimeSpecTokens: runtimeSpec,
            enableSparseSfaC8: enableSparseSfaC8,
            enableSparseLiC8: enableSparseLiC8,
            deviceFamily: normalizeDeviceFamily(deviceType),
            kvCacheDtype: kvCacheDtype,
          }) : null;
          stageResults.push(evaluateCombo(combo, buildComboOpts(
            view, sKv, sBl, sV4, sV41, sGlm, sEpWeight, sEpSrc)));
        }
        // 聚合:binding stage = 真实 KV 容量瓶颈级(先比 kv_cache_size,再比 available_kv_gb);并发/kvs = 各 stage 最小值
        let bindingI = 0;
        for (let i = 1; i < stageResults.length; i++) {
          const curKvs = stageResults[i].kv_cache_size || 0;
          const bestKvs = stageResults[bindingI].kv_cache_size || 0;
          const curKvGb = stageResults[i].available_kv_gb || 0;
          const bestKvGb = stageResults[bindingI].available_kv_gb || 0;
          if (curKvs < bestKvs || (curKvs === bestKvs && curKvGb < bestKvGb)) bindingI = i;
        }
        const binding = stageResults[bindingI];
        const final = Object.assign({}, binding);
        for (const f of ["max_concurrency_memory", "max_concurrency_typical",
          "max_concurrency_vllm", "max_concurrency_memory_linear",
          "kv_cache_size", "peak_kv_cache_size"]) {
          const vals = stageResults.map((r) => r[f]).filter((v) => v !== undefined && v !== null);
          if (vals.length) final[f] = Math.min(...vals);
        }
        const sweeps = stageResults.map((r) => dget(r, "effective_concurrency", null))
          .filter((ec) => ec && ec.sweep);
        if (sweeps.length && sweeps.every((s) => s.sweep.length === sweeps[0].sweep.length)) {
          const agg = [];
          for (let i = 0; i < sweeps[0].sweep.length; i++) {
            const row = Object.assign({}, sweeps[0].sweep[i]);
            row.effective_concurrency = Math.min(...sweeps.map((s) => s.sweep[i].effective_concurrency));
            const raws = sweeps.map((s) => s.sweep[i].raw_concurrency)
              .filter((v) => v !== undefined && v !== null);
            if (raws.length) row.raw_concurrency = Math.min(...raws);
            agg.push(row);
          }
          final.effective_concurrency = Object.assign({}, binding.effective_concurrency, { sweep: agg });
        }
        const pdStages = stageResults.map((r) => dget(r, "pd_concurrency", null))
          .filter((pd) => pd && pd.prefill && pd.decode);
        if (pdStages.length) {
          let minP = pdStages[0].prefill;
          let minD = pdStages[0].decode;
          let minSmP = pdStages[0].prefill;
          let minSmD = pdStages[0].decode;
          for (let i = 1; i < pdStages.length; i++) {
            if (pdStages[i].prefill.blocks_fit_per_rank < minP.blocks_fit_per_rank) minP = pdStages[i].prefill;
            if (pdStages[i].decode.blocks_fit_per_rank < minD.blocks_fit_per_rank) minD = pdStages[i].decode;
            if (pdStages[i].prefill.single_max_tokens != null
              && (minSmP.single_max_tokens == null || pdStages[i].prefill.single_max_tokens < minSmP.single_max_tokens)) {
              minSmP = pdStages[i].prefill;
            }
            if (pdStages[i].decode.single_max_tokens != null
              && (minSmD.single_max_tokens == null || pdStages[i].decode.single_max_tokens < minSmD.single_max_tokens)) {
              minSmD = pdStages[i].decode;
            }
          }
          let aggLengthSweep = pdStages[0].length_sweep ? pdStages[0].length_sweep.map((pt) => Object.assign({}, pt)) : [];
          if (aggLengthSweep.length && pdStages.length > 1) {
            for (let j = 0; j < aggLengthSweep.length; j++) {
              aggLengthSweep[j].prefill_per_rank = Math.min(...pdStages.map((s) => (s.length_sweep && s.length_sweep[j]) ? s.length_sweep[j].prefill_per_rank : aggLengthSweep[j].prefill_per_rank));
              aggLengthSweep[j].prefill_total = Math.min(...pdStages.map((s) => (s.length_sweep && s.length_sweep[j]) ? s.length_sweep[j].prefill_total : aggLengthSweep[j].prefill_total));
              aggLengthSweep[j].decode_per_rank = Math.min(...pdStages.map((s) => (s.length_sweep && s.length_sweep[j]) ? s.length_sweep[j].decode_per_rank : aggLengthSweep[j].decode_per_rank));
              aggLengthSweep[j].decode_total = Math.min(...pdStages.map((s) => (s.length_sweep && s.length_sweep[j]) ? s.length_sweep[j].decode_total : aggLengthSweep[j].decode_total));
            }
          }
          final.pd_concurrency = {
            prefill: Object.assign({}, minP, {
              single_max_tokens: minSmP.single_max_tokens,
              single_max_detail: minSmP.single_max_detail,
            }),
            decode: Object.assign({}, minD, {
              single_max_tokens: minSmD.single_max_tokens,
              single_max_detail: minSmD.single_max_detail,
            }),
            length_sweep: aggLengthSweep,
          };
        }
        final.pipeline_parallel_size = pp;
        final.pp_layer_partition = partition;
        final.pp_binding_stage = bindingI;
        final.pp_stages = views.map((view, i) => ({
          index: view._pp_stage.index,
          layers: view._pp_stage.end - view._pp_stage.start,
          layer_range: [view._pp_stage.start, view._pp_stage.end],
          weight_per_npu_gb: stageResults[i].weight_per_npu_gb,
          available_kv_gb: stageResults[i].available_kv_gb,
          num_blocks: stageResults[i].num_blocks,
          max_concurrency_memory: stageResults[i].max_concurrency_memory,
          max_concurrency_vllm: stageResults[i].max_concurrency_vllm,
          kv_cache_size: dget(stageResults[i], "kv_cache_size", null),
        }));
        results.push(final);
        continue;
      }

      // 每卡权重只来自 checkpoint 实读（weight_full_gb 由目录仓库总量给出）。
      const ckptWeightGb = parseFloat(dget(parallel, "checkpoint_weight_gb_per_npu", null));
      if (!(Number.isFinite(ckptWeightGb) && ckptWeightGb > 0)) {
        throw new Error(
          "无法计算每卡权重：未取得 checkpoint 实读值。"
          + "请等待左上角「权重清单」加载完成（会从 ModelScope 拉取 safetensors header 求和），"
          + "或确认该模型的权重仓库可访问。");
      }
      results.push(evaluateCombo(combo, buildComboOpts(
        profile, { source: kvSource, bpt: kvBpt }, blockLayout, v4Layout, v41Layout, glmDsa,
        ckptWeightGb, "checkpoint_actual")));
    }

    const kvPageAlignFactor = dget(profile, "has_linear_attention", null)
      ? ((results.length && dget(results[0], "kv_page_alignment_factor", null))
        ? dget(results[0], "kv_page_alignment_factor", null)
        : dget(defaults, "kv_page_alignment_factor", null))
      : dget(defaults, "kv_page_alignment_factor", null);

    return {
      model: model,
      quantization: dget(parallel, "quantization", null),
      device_type: dget(parallel, "device_type", null),
      npu_hbm_gb: dget(defaults, "npu_hbm_gb", null),
      input_len: inputLen,
      output_len: outputLen,
      max_model_len: resolvedMaxModelLen,
      max_num_seqs: resolvedMaxNumSeqs,
      num_speculative_tokens: runtimeSpec,
      num_speculative_tokens_source: specSource,
      mtp_runtime_enabled: runtimeSpec > 0,
      enable_prefix_caching: prefixOn,
      prefix_caching_source: enablePrefixCaching === null ? "vllm_default(True)" : "explicit",
      weight_breakdown: (v4Layout || v41Layout) ? null : (dget(profile, "weight_breakdown", null) || null),
      kv_bytes_per_token: glmDsa ? glmDsa.effective_bytes_per_token
        : (v41Layout ? v41Layout.effective_bytes_per_token
          : (v4Layout ? v4Layout.effective_bytes_per_token
            : (results.length && results[0].all_layers_kv_bytes_per_token !== undefined
              ? results[0].kv_bytes_per_token : kvBpt))),
      kv_bytes_source: glmDsa ? "glm_dsa_structural_layered"
        : (v41Layout ? "v41_structural_layered"
          : (v4Layout ? "v4_structural_layered"
            : (results.length && results[0].all_layers_kv_bytes_per_token !== undefined
              ? results[0].kv_bytes_source : kvSource))),
      num_kv_layers: dget(profile, "num_kv_layers", null),
      num_kv_layers_source: dget(profile, "num_kv_layers_source", null),
      head_dim: dget(profile, "head_dim", null),
      head_dim_source: dget(profile, "head_dim_source", null),
      num_key_value_heads: dget(profile, "num_key_value_heads", null),
      mtp_num_layers: dget(profile, "mtp_num_layers", null),
      num_linear_attn_layers: dget(profile, "num_linear_attn_layers", null),
      has_linear_attention: dget(profile, "has_linear_attention", null),
      num_linear_groups: dget(profile, "num_linear_groups", null),
      kv_group_size: dget(profile, "kv_group_size", null),
      kv_padding_waste: dget(profile, "kv_padding_waste", null),
      compress_ratios: dget(profile, "compress_ratios", null),
      index_head_dim: dget(profile, "index_head_dim", null),
      kv_lora_rank: dget(profile, "kv_lora_rank", null),
      qk_rope_head_dim: dget(profile, "qk_rope_head_dim", null),
      qk_nope_head_dim: dget(profile, "qk_nope_head_dim", null),
      v_head_dim: dget(profile, "v_head_dim", null),
      sliding_window: dget(profile, "sliding_window", null),
      index_topk: dget(profile, "index_topk", null),
      index_n_heads: dget(profile, "index_n_heads", null),
      indexer_types: dget(profile, "indexer_types", null),
      v4_structural: !v4Layout ? null : {
        is_v4: true,
        num_layers: v4Layout.num_layers,
        ratio_counts: v4Layout.ratio_counts,
        num_blocks_per_request: v4Layout.num_blocks_per_request,
        typical_num_blocks_per_request: dget(v4Layout, "typical_num_blocks_per_request", null),
        nbpr_vllm: dget(v4Layout, "nbpr_vllm", null),
        admission_length: dget(v4Layout, "admission_length", null),
        typical_length: dget(v4Layout, "typical_length", null),
        pool_bytes_per_block: v4Layout.pool_bytes_per_block,
        layer_tuple_page_bytes: v4Layout.layer_tuple_page_bytes,
        num_layer_tuples: v4Layout.num_layer_tuples,
        sum_stride_bytes: v4Layout.sum_stride_bytes,
        unify_pad_factor: v4Layout.unify_pad_factor,
        block_size_resolved: v4Layout.block_size_resolved,
        launch_block_size: dget(v4Layout, "launch_block_size", null),
        device_family: dget(v4Layout, "device_family", "A2"),
        steady_blocks_per_request: dget(v4Layout, "steady_blocks_per_request", null),
        transient_blocks_per_pool: dget(v4Layout, "transient_blocks_per_pool", null),
        steady_dims: dget(v4Layout, "steady_dims", null),
        in_flight_tokens: v4Layout.in_flight_tokens,
        groups: dget(v4Layout, "groups", null),
        kv_bytes_source: "v4_structural_layered",
      },
      glm_dsa_structural: !glmDsa ? null : {
        is_glm_dsa: true,
        num_layers: glmDsa.num_layers,
        mtp_layers: glmDsa.mtp_layers,
        indexer_counts: glmDsa.indexer_counts,
        sum_page_bytes_per_block: glmDsa.sum_page_bytes_per_block,
        full_page_bytes: glmDsa.full_page_bytes,
        shared_page_bytes: glmDsa.shared_page_bytes,
        main_per_token_bytes: glmDsa.main_per_token_bytes,
        indexer_k_per_token_bytes: glmDsa.indexer_k_per_token_bytes,
        indexer_scale_per_token_bytes: glmDsa.indexer_scale_per_token_bytes,
        effective_bytes_per_token: glmDsa.effective_bytes_per_token,
        c8_mode: glmDsa.c8_mode,
        num_blocks_per_request: glmDsa.num_blocks_per_request,
        typical_num_blocks_per_request: dget(glmDsa, "typical_num_blocks_per_request", null),
        admission_length: dget(glmDsa, "admission_length", null),
        typical_length: dget(glmDsa, "typical_length", null),
        block_size_resolved: glmDsa.block_size_resolved,
        kv_bytes_source: "glm_dsa_structural_layered",
      },
      block_size: blockLayout.block_size,
      overhead_blocks: blockLayout.overhead_blocks,
      overhead_blocks_runtime: dget(blockLayout, "overhead_blocks_runtime", null),
      overhead_source: blockLayout.overhead_source,
      mamba_cache_mode: dget(blockLayout, "mamba_cache_mode", null),
      kv_page_alignment_factor: kvPageAlignFactor,
      memory_defaults: {
        npu_hbm_gb: dget(defaults, "npu_hbm_gb", null),
        os_reserved_gb: dget(defaults, "os_reserved_gb", null),
        gpu_memory_utilization: dget(defaults, "gpu_memory_utilization", null),
        peak_activation_gb: dget(defaults, "peak_activation_gb", null),
        peak_activation_gb_v4: dget(defaults, "peak_activation_gb_v4", null),
        non_torch_gb: dget(defaults, "non_torch_gb", null),
        npu_graph_gb: dget(defaults, "npu_graph_gb", null),
        kv_block_size: dget(defaults, "kv_block_size", null),
        mtp_num_speculative_tokens: dget(defaults, "mtp_num_speculative_tokens", null),
        kv_page_alignment_factor: dget(defaults, "kv_page_alignment_factor", null),
        v4_unify_pad_factor: dget(defaults, "v4_unify_pad_factor", 1.0),
      },
      combinations: results,
    };
  }

  /** preset input 直入(md 解析已前移至构建期;overrides 对应 Python CLI 覆盖层)。 */
  function evaluateFromConfig(input, overrides) {
    if (overrides === undefined) overrides = {};
    const ov = (k) => (k in overrides && overrides[k] !== null && overrides[k] !== undefined)
      ? overrides[k] : undefined;
    const serving = dget(input, "serving", null) || {};
    const model = dget(input, "model", null);
    const quantization = dget(input, "quantization", null);
    const numNpus = Math.trunc(dget(input, "num_npus", null) || 0);
    const deviceType = dget(input, "device_type", null) || "";
    // input_len 默认已是最终 prompt 长度(UI 会先把 chat 模板增量折算进去);
    // API 调用方也可以传原始 input_len + chat_template,由引擎补固定增量。
    // 增量按模型族查表(common.js CHAT_TEMPLATE_TOKENS);未校准的族返回 null → 按 0 计。
    // model_type 直接取自 input.model_config（profile 在本函数更靠后才构建）。
    const chatMode = dget(input, "chat_template", null);
    const rawChatCfg = dget(input, "model_config", null);
    const innerChatCfg = (rawChatCfg && typeof rawChatCfg === "object")
      ? KVC.util.innerConfig(rawChatCfg) : null;
    const chatModelType = dget(innerChatCfg, "model_type", null)
      || dget(rawChatCfg, "model_type", null)
      || dget(input, "model_type", null);
    const chatTokenRaw = chatMode
      ? chatTemplateTokens(chatMode, chatModelType) : 0;
    const chatTokens = (chatTokenRaw === null) ? 0 : chatTokenRaw;
    const chatTemplateCalibrated = (chatTokenRaw !== null);
    const inputLen = Math.trunc(dget(input, "input_len", null) || 0) + chatTokens;
    const outputLen = Math.trunc(dget(input, "output_len", null) || 0);
    if (!(model && quantization && numNpus && deviceType)) {
      throw new Error(
        "deploy-config.md missing basic params (model/quantization/"
        + `num_npus/device_type): model=${pyRepr(model)} quant=${pyRepr(quantization)} `
        + `npus=${numNpus} device=${pyRepr(deviceType)}`);
    }
    // 设备 × 量化兼容性:FP8 / FP4(含 fp4+fp8 混合)仅 950PR / 950DT(A5 家族)支持;
    // A2(A2/A3) 只支持 bf16 / w8a8 / w4a8。
    {
      const qk = String(quantization || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      const needsFp = qk === "fp8" || qk.indexOf("fp4") === 0;
      if (needsFp && normalizeDeviceFamily(deviceType) !== "A5") {
        throw new Error(
          `设备 ${deviceType} 不支持 ${quantization}:FP8 / FP4 仅 950PR / 950DT 支持`
          + "(A2 / A3 请用 bf16 / w8a8 / w4a8)");
      }
      // KV 精度 / experts 精度也受设备约束(A2/A3 无 fp8 KV、无 fp4 experts)。
      const kvDt = String(dget(input, "kv_cache_dtype", null) || "").toLowerCase();
      const expDt = String(dget(input, "expert_dtype", null) || "").toLowerCase();
      const nonA5 = normalizeDeviceFamily(deviceType) !== "A5";
      if (nonA5 && kvDt === "fp8") {
        throw new Error(`设备 ${deviceType} 不支持 kv_cache_dtype=fp8:仅 950PR / 950DT 支持`);
      }
      if (nonA5 && expDt === "fp4") {
        throw new Error(`设备 ${deviceType} 不支持 expert_dtype=fp4:FP4 experts 仅 950PR / 950DT 支持`);
      }
    }

    // 运行时 MTP:overrides → serving → 0
    const runtimeSpec = ov("num_speculative_tokens") !== undefined
      ? Math.trunc(overrides.num_speculative_tokens)
      : Math.trunc(dget(serving, "num_speculative_tokens", null) || 0);

    const profile = KVC.profile.buildModelProfile(
      model, quantization, dget(input, "model_config", null), runtimeSpec);


    const topo = resolveWorldSize(numNpus, deviceType);
    const worldSize = Math.trunc(topo.world_size || numNpus);
    const tp = ov("tp") !== undefined ? Math.trunc(overrides.tp)
      : Math.trunc(dget(serving, "tp", null) || worldSize);
    if (worldSize % tp !== 0) {
      throw new Error(
        `TP=${tp} does not divide world_size=${worldSize} `
        + `(num_npus=${numNpus}, device=${deviceType})`);
    }
    // PP: world = dp × tp × pp(vLLM pipeline grid);pp>1 时 dp 除以 tp×pp
    const pp = Math.trunc(dget(serving, "pipeline_parallel_size", null) || 1);
    const partitionRaw = dget(serving, "pp_layer_partition", null);
    let dp;
    if (pp > 1) {
      if ((Math.floor(worldSize / tp)) % pp !== 0) {
        throw new Error(
          `PP=${pp} does not divide remaining ranks ${Math.floor(worldSize / tp)} `
          + `(world_size=${worldSize}, tp=${tp}, num_npus=${numNpus}, device=${deviceType})`);
      }
      dp = Math.floor(worldSize / (tp * pp));
    } else {
      dp = Math.floor(worldSize / tp);
    }
    // serving.dp 显式指定时须与卡数一致(world = dp×tp×pp),否则报错提醒。
    // Python 引擎不读 serving.dp(恒按 world÷TP÷PP 推导),此校验为表单独立
    // 扩展口径,与下方 serving.ep 校验同构;golden 输入的 dp 均与推导一致。
    const dpCfg = dget(serving, "dp", null);
    if (dpCfg) {
      const dpUser = Math.trunc(dpCfg);
      if (dpUser * tp * pp !== worldSize) {
        const dpc = Math.trunc(dget(topo, "dies_per_card", 1) || 1);
        const hint = (dpc > 1 && (dpUser * tp * pp) % dpc !== 0)
          ? `（${deviceType} 每卡含 ${dpc} die，DP×TP×PP 须为 ${dpc} 的倍数）`
          : `；应为 DP=${dp} 或留空(=world÷TP÷PP)`;
        throw new Error(
          `DP=${dpUser} 与卡数不匹配: DP×TP×PP=${dpUser * tp * pp} ≠ world_size=${worldSize} `
          + `(tp=${tp}, pp=${pp}, num_npus=${numNpus}, device=${deviceType})${hint}`);
      }
    }
    const isMoe = Boolean(profile.is_moe);
    let ep = null;
    const enableEpInput = dget(serving, "enable_expert_parallel", null);
    if (isMoe) {
      // serving.ep 显式指定时用之(须整除 DP×TP);enable_expert_parallel=false 时按 TP 切分(ep=tp);
      // 缺省保持引擎口径 dp×tp
      const epCfg = dget(serving, "ep", null);
      ep = epCfg ? Math.trunc(epCfg) : (enableEpInput === false ? tp : dp * tp);
      if (epCfg && (dp * tp) % ep !== 0) {
        throw new Error(`EP=${ep} 必须整除 DP×TP=${dp * tp} (world_size=${worldSize})`);
      }
    }
    const label = `DP${dp}TP${tp}` + (pp > 1 ? `PP${pp}` : "") + (isMoe ? `EP${ep}` : "");
    const combo = { dp: dp, tp: tp, ep: ep, label: label };
    if (pp > 1) combo.pp = pp;
    const combinations = [combo];

    const parallel = {
      model: model,
      quantization: quantization,
      device_type: deviceType,
      num_npus: numNpus,
      num_cards: numNpus,
      dies_per_card: dget(topo, "dies_per_card", 1),
      world_size: worldSize,
      input_len: inputLen,
      output_len: outputLen,
      // 手动指定的 KV Cache Memory(每卡/rank,GiB);空 = 走预算链
      kv_cache_memory_gb: dget(input, "kv_cache_memory_gb", null),
      // 芯片显存(GiB):显式值优先于设备表默认
      npu_hbm_override_gb: dget(input, "npu_hbm_override_gb", null),
      // KV 缓存精度:auto / fp8 / bf16(V4 页表选择用)
      kv_cache_dtype: dget(input, "kv_cache_dtype", null),
      // experts 量化:auto / fp4 / fp8 / w8a8 / w4a8(默认取 model_config.expert_dtype)
      expert_dtype: dget(input, "expert_dtype", null),
      launch_block_size: dget(serving, "block_size", null),
      // 模型目录(visualizer)权重仓库的实测总量(GiB,全模型);引擎按自身分片比例缩放到每卡
      weight_full_gb: dget(input, "weight_full_gb", null),
      // checkpoint 实读的每卡权重(GiB):UI 权重清单加载完后给出,直接替代结构推导
      checkpoint_weight_gb_per_npu: dget(input, "checkpoint_weight_gb_per_npu", null),
      // peak activation / non-torch 结构估算的模型三维(UI 从 config 取)
      mem_model_dims: dget(input, "mem_model_dims", null),
      model_config: rawChatCfg,
      // DSA CP(默认开):关掉后 wq_b 从复制变成 ÷TP
      enable_dsa_cp: ("enable_dsa_cp" in input) ? input.enable_dsa_cp : null,
      enable_expert_parallel: enableEpInput,
      spec_method: dget(input, "spec_method", null) || dget(serving, "spec_method", null),
      use_v2_model_runner: ("use_v2_model_runner" in input) ? input.use_v2_model_runner
        : dget(serving, "use_v2_model_runner", null),
      profile: profile,
      combinations: combinations,
      current: { dp: dp, tp: tp },
      pipeline_parallel_size: pp,
    };
    if (pp > 1) parallel.pp_layer_partition = partitionRaw;

    // c8 / prefix:overrides(UI 表单)优先,否则 preset 构建期已解析的值
    const enableSfaC8 = ov("enable_sparse_sfa_c8") !== undefined
      ? Boolean(overrides.enable_sparse_sfa_c8)
      : Boolean(dget(input, "enable_sparse_sfa_c8", false));
    const enableLiC8 = ov("enable_sparse_li_c8") !== undefined
      ? Boolean(overrides.enable_sparse_li_c8)
      : Boolean(dget(input, "enable_sparse_li_c8", false));
    const enablePrefixCaching = ov("enable_prefix_caching") !== undefined
      ? overrides.enable_prefix_caching
      : ("enable_prefix_caching" in input ? input.enable_prefix_caching : null);

    function cliOrServing(key) {
      if (ov(key) !== undefined) return overrides[key];
      return dget(serving, key, null);
    }

    // 模型条目可带 `defaults`(部分覆盖 memory defaults,JS-only 扩展):例如
    // DeepSeek-V4-Flash-0731/DSpark 的实测峰值激活 1.45 GiB。golden 输入不含该键,
    // 对拍不受影响。
    let effectiveDefaults = (overrides && overrides.defaults) ? overrides.defaults : undefined;
    const modelDefaults = dget(input, "defaults", null);
    if (modelDefaults) {
      effectiveDefaults = Object.assign({}, effectiveDefaults || loadMemoryDefaults(), modelDefaults);
    }

    // 显式传入 peak activation / non-torch 的三维(UI 与 golden 都走这条路径)
    const inputDims = dget(input, "mem_model_dims", null);
    if (inputDims) parallel.mem_model_dims = inputDims;

    const res = evaluateFromParallelJson(parallel, effectiveDefaults, {
      contextLen: ov("context_len") !== undefined ? overrides.context_len : null,
      maxModelLen: cliOrServing("max_model_len"),
      maxNumSeqs: cliOrServing("max_num_seqs"),
      maxNumBatchedTokens: cliOrServing("max_num_batched_tokens"),
      numSpeculativeTokens: runtimeSpec,
      gpuMemoryUtilization: cliOrServing("gpu_memory_utilization"),
      enableSparseSfaC8: enableSfaC8,
      enableSparseLiC8: enableLiC8,
      asyncScheduling: ov("async_scheduling") !== undefined ? overrides.async_scheduling
        : dget(serving, "async_scheduling", null),
      pipelineParallelSize: cliOrServing("pipeline_parallel_size"),
      enablePrefixCaching: enablePrefixCaching,
      useV2ModelRunner: ov("use_v2_model_runner") !== undefined ? overrides.use_v2_model_runner
        : dget(parallel, "use_v2_model_runner", null),
    });
    if (chatMode && chatMode !== "none") {
      res.chat_template_calibrated = chatTemplateCalibrated;
    }
    return res;
  }

  KVC.evaluate = { deviceMapLookup, evaluateCombo, evaluateFromParallelJson, evaluateFromConfig, chatTemplateTokens, CHAT_TEMPLATE_TOKENS, dpScaleEffectiveConcurrency };
})(globalThis);
