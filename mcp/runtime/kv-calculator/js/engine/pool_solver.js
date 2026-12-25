/* pool_solver.js — 统一 BlockPool 并发、锯齿峰值、多 Chunk 挤占与单请求最长上下文求解器。
   100% 基于 vLLM / vllm-ascend 源码公式推导（零实测校准系数），覆盖全部 8 大架构家族：
   V4、V4.1、GLM-DSA / DS-V3.2 / Hy4、SWA+Full、LinearHybrid、MSA、MLA、Standard GQA。

   源码依据：
     - kv_cache_manager.py:508-524        Check ① 全序列准入闸门（受 sliding_window - 1 + inFlightCap 封顶）
     - kv_cache_manager.py:526-544        Check ② / Decode 槽位分配：
         num_tokens_need_slot      = (L - 1) + (1 + spec) + spec = L + 2 * spec（Sync/Async 相同）
         processed_computed_tokens = Async: max(0, L - 2 - spec) ；Sync: max(0, L - 1)
     - single_type_kv_cache_manager.py:211,243-246,712,1178-1181
         alloc   = ceil(need_slot / block_size)
         skipped = floor(max(0, processed - window + 1) / block_size)
         held    = max(0, alloc - skipped)
     - scheduler.py:663,808,1035          Chunked prefill 预算扣减（每运行 Decode 占 1 + spec + draft_slots）
     - block_pool.py:193                  null_block 占位：运行期 usable = max(0, N - 1)
     - kv_cache_utils.py:1094             启动日志 max_concurrency_vllm / kv_cache_size 用完整 N（不减 1） */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, roundN } = KVC.util;

  function gcd(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    while (b) { const t = a % b; a = b; b = t; }
    return a || 1;
  }

  function lcm(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    if (!a || !b) return Math.max(a, b, 1);
    return Math.trunc((a / gcd(a, b)) * b);
  }

  /** kv_cache_manager.py:526-529: num_tokens_need_slot = (ctx - 1) + (1 + spec) + spec = ctx + 2*spec。
   *  Sync 与 Async 仅在 num_in_flight_tokens（回收边界）有别，need_slot 公式完全一致。 */
  function needSlotTokens(ctx, specTokens) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const s = Math.max(0, Math.trunc(specTokens || 0));
    return c > 0 ? (c + 2 * s) : 0;
  }

  /** kv_cache_manager.py:540-544: 回收边界 = (ctx - 1) - num_in_flight_tokens。
   *  Async: in_flight = 1 + spec → ctx - 2 - spec；Sync: in_flight = 0 → ctx - 1。 */
  function processedTokens(ctx, specTokens, asyncOn) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const s = Math.max(0, Math.trunc(specTokens || 0));
    if (c <= 0) return 0;
    return asyncOn ? Math.max(0, c - 2 - s) : Math.max(0, c - 1);
  }

  /** 单组 SWA（含 V4 压缩状态组）在逻辑上下文长度 ctx 时的精确持有块数。 */
  function swaGroupHeld(ctx, blockSize, window, specTokens, asyncOn) {
    const bs = Math.max(1, Math.trunc(blockSize || 1));
    const win = Math.max(1, Math.trunc(window || 1));
    const needSlot = needSlotTokens(ctx, specTokens);
    const alloc = needSlot > 0 ? cdiv(needSlot, bs) : 0;
    const processed = processedTokens(ctx, specTokens, asyncOn);
    const skippedTokens = Math.max(0, processed - win + 1);
    const skipped = Math.floor(skippedTokens / bs);
    const held = Math.max(0, alloc - skipped);
    return {
      need_slot_tokens: needSlot,
      alloc_blocks: alloc,
      processed_computed_tokens: processed,
      skipped_tokens: skippedTokens,
      skipped_blocks: skipped,
      held: held,
    };
  }

  /** Check ① SWA 组准入块数（kv_cache_manager.py:508-524 / sliding_window_manager.py:113-124）。 */
  function swaAdmissionBlocks(promptTokens, blockSize, window, inFlightCap, maxModelLen) {
    const bs = Math.max(1, Math.trunc(blockSize || 1));
    const prompt = Math.max(0, Math.trunc(promptTokens || 0));
    if (prompt <= 0) return 0;
    const baseCap = Math.max(Math.trunc(window || 0) - 1, 0) + Math.max(0, Math.trunc(inFlightCap || 0));
    const capLen = maxModelLen > 0 ? Math.min(baseCap, Math.trunc(maxModelLen)) : baseCap;
    const cap = cdiv(capLen, bs) + 1;
    return Math.min(cdiv(prompt, bs), cap);
  }

  /** 构造各架构的标准 GroupSpec 数组。 */
  function buildV4Groups(sd) {
    if (!sd || !sd.mla_block) return [];
    return [
      { id: "g0_mla_c4", kind: "full", blockSize: sd.mla_block * 4, count: 1 },
      { id: "g1_mla_c128", kind: "full", blockSize: sd.mla_block * 128, count: 1 },
      { id: "g2_swa", kind: "swa", blockSize: sd.swa_block, window: sd.window, count: 2 },
      { id: "g4_c4_state", kind: "swa", blockSize: sd.c4_block, window: sd.c4_window, count: 1 },
      { id: "g5_c128_state", kind: "swa", blockSize: sd.c128_block, window: sd.c128_window, count: 1 },
    ];
  }

  function buildV41Groups(blockSize, window, swaGroups, hasStateGroup) {
    const bs = Math.max(1, Math.trunc(blockSize || 128));
    const out = [
      { id: "g0_full", kind: "full", blockSize: bs, count: 1 },
    ];
    if (hasStateGroup) {
      out.push({ id: "g1_state", kind: "circular_state", blocks: 1, count: 1 });
    }
    if (swaGroups > 0) {
      out.push({ id: "g_swa", kind: "swa", blockSize: bs, window: Math.max(1, Math.trunc(window || 128)), count: Math.trunc(swaGroups) });
    }
    return out;
  }

  function buildLinearOrSwaGroups(blockSize, numFullGroups, numSwGroups, swWin, overheadRt) {
    const bs = Math.max(1, Math.trunc(blockSize || 16));
    const out = [];
    const nFull = Math.max(0, Math.trunc(numFullGroups || 0));
    const nSw = Math.max(0, Math.trunc(numSwGroups || 0));
    if (nFull > 0) {
      out.push({ id: "full", kind: "full", blockSize: bs, count: nFull });
    }
    if (nSw > 0 && swWin > 0) {
      out.push({ id: "swa", kind: "swa", blockSize: bs, window: Math.trunc(swWin), count: nSw });
    }
    if (overheadRt > 0) {
      out.push({ id: "overhead", kind: "fixed_overhead", blocks: Math.trunc(overheadRt), count: 1 });
    }
    return out;
  }

  /** 计算给定逻辑上下文长度 ctx 下全部组的私有持有块数与共享前缀块数。 */
  function evalGroupsHeldAt(groups, ctx, specTokens, asyncOn, sharedPrefixLen) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    const needSlot = needSlotTokens(c, specTokens);
    let total = 0;
    let shared = 0;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        const alloc = needSlot > 0 ? cdiv(needSlot, bs) : 0;
        shared += cnt * sh;
        total += cnt * Math.max(0, alloc - sh);
      } else if (g.kind === "swa") {
        const h = c > 0 ? swaGroupHeld(c, g.blockSize, g.window, specTokens, asyncOn).held : 0;
        total += cnt * h;
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        total += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }
    return { total: total, shared: shared };
  }

  /** 精确求解解码生命周期 [L_start, L_end] 的起始持有、终态持有与周期锯齿最大峰值（O(lcm) 精确解，无近似）。 */
  function evalDecodeLifetimeStats(groups, inputLen, outputLen, specTokens, asyncOn, sharedPrefixLen) {
    const il = Math.max(0, Math.trunc(inputLen || 0));
    const ol = Math.max(0, Math.trunc(outputLen || 0));
    const startLen = Math.max(1, il);
    const endLen = Math.max(1, il + ol);
    const startRes = evalGroupsHeldAt(groups, startLen, specTokens, asyncOn, sharedPrefixLen);
    const endRes = evalGroupsHeldAt(groups, endLen, specTokens, asyncOn, sharedPrefixLen);

    let hasSwa = false;
    let period = 1;
    let maxWin = 0;
    for (const g of groups) {
      if (g.kind === "swa") {
        hasSwa = true;
        period = lcm(period, Math.max(1, Math.trunc(g.blockSize || 1)));
        maxWin = Math.max(maxWin, Math.trunc(g.window || 0));
      }
    }

    if (!hasSwa || ol <= 0) {
      return {
        start_len: startLen,
        end_len: endLen,
        start_held: startRes.total,
        end_held: endRes.total,
        peak_held: Math.max(startRes.total, endRes.total),
        peak_context_len: endRes.total >= startRes.total ? endLen : startLen,
        sawtooth_delta: Math.max(0, startRes.total - endRes.total),
        shared: endRes.shared,
      };
    }

    // SWA 持有量在进入稳态滑窗后以 period = lcm(swa_block_sizes) 为周期，且 Full 组关于 L 单调不减；
    // 因此最大值必出现在最后 1 个完整周期 [endLen - period + 1, endLen] 或滑窗尚未满时的初始区段。
    let peak = endRes.total;
    let peakLen = endLen;
    const scanRange = (lo, hi) => {
      for (let L = lo; L <= hi; L++) {
        const h = evalGroupsHeldAt(groups, L, specTokens, asyncOn, sharedPrefixLen).total;
        if (h > peak) {
          peak = h;
          peakLen = L;
        }
      }
    };
    const span = endLen - startLen;
    if (span <= 2048) {
      scanRange(startLen, endLen);
    } else {
      const tailLo = Math.max(startLen, endLen - Math.max(period, 128) + 1);
      scanRange(tailLo, endLen);
      const warmupHi = Math.min(tailLo - 1, maxWin + 2 * Math.max(0, Math.trunc(specTokens || 0)) + period + 4);
      if (warmupHi >= startLen) {
        scanRange(startLen, warmupHi);
      }
    }

    return {
      start_len: startLen,
      end_len: endLen,
      start_held: startRes.total,
      end_held: endRes.total,
      peak_held: peak,
      peak_context_len: peakLen,
      sawtooth_delta: Math.max(0, peak - endRes.total),
      shared: endRes.shared,
    };
  }

  /** 模拟 scheduler.py:663,808,1035 的 Check ①、Check ②、多 Chunk Prefill 峰值与 Async Decode-1 瞬时峰值。 */
  function evalAdmissionAndChunkPeak(groups, promptTokens, sharedPrefixLen, opts) {
    const o = opts || {};
    const prompt = Math.max(0, Math.trunc(promptTokens || 0));
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const fullPrompt = mml > 0 ? Math.min(prompt, mml) : prompt;
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const mnbts = Math.max(0, Math.trunc(o.mnbts || 0));
    const draftSlots = Math.max(0, Math.trunc(o.draftSlots || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const runningDecodes = Math.max(0, Math.trunc(o.runningDecodes || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));

    if (fullPrompt <= 0) {
      return {
        check1: 0, check2: 0, multi_chunk_peak: 0, decode1_peak: 0,
        required: 0, shared: 0, chunks: 0,
      };
    }

    // 共享前缀块仅扣减 Full 组
    let shared = 0;
    let minCachedTokens = shLen;
    let hasFullGroup = false;
    for (const g of groups) {
      if (g.kind === "full") {
        hasFullGroup = true;
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        shared += cnt * sh;
        minCachedTokens = Math.min(minCachedTokens, sh * bs);
      }
    }
    const cachedTokens = hasFullGroup ? minCachedTokens : 0;

    // Check ①: full_sequence_must_fit (kv_cache_manager.py:508-524)
    let check1 = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        check1 += cnt * Math.max(0, cdiv(fullPrompt, bs) - sh);
      } else if (g.kind === "swa") {
        check1 += cnt * swaAdmissionBlocks(fullPrompt, g.blockSize, g.window, inFlightCap, mml);
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        check1 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    // Check ②: 首 Chunk 分配 (mnbts - draftSlots) + spec
    const privPrompt = Math.max(1, fullPrompt - cachedTokens);
    const idleBudget = mnbts > 0 ? Math.max(1, mnbts - draftSlots) : privPrompt;
    const chunk1Main = Math.min(privPrompt, idleBudget);
    const chunk1Need = mml > 0 ? Math.min(mml, chunk1Main + spec) : (chunk1Main + spec);
    let check2 = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full" || g.kind === "swa") {
        check2 += cnt * cdiv(chunk1Need, Math.max(1, Math.trunc(g.blockSize || 1)));
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        check2 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    // 多 Chunk 逐步推进（scheduler.py:808: 每运行 Decode 占用 1 + spec + draftSlots）
    const decodeSlotCost = 1 + spec + draftSlots;
    const stepBudget = mnbts > 0
      ? Math.max(1, mnbts - draftSlots - runningDecodes * decodeSlotCost)
      : privPrompt;
    const totalChunks = fullPrompt > cachedTokens
      ? cdiv(fullPrompt - cachedTokens, stepBudget) : 0;
    function evalChunkAt(k) {
      const computed = cachedTokens + (k - 1) * stepBudget;
      const step = (k < totalChunks) ? stepBudget : (fullPrompt - computed);
      const prevStep = (k === 1) ? 0 : stepBudget;
      const isLast = (k === totalChunks);
      const needRaw = computed + step + (isLast ? spec : 0);
      const need = mml > 0 ? Math.min(mml, needRaw) : needRaw;
      const proc = asyncOn ? Math.max(0, computed - prevStep) : computed;

      let stepBlocks = admOverheadDelta;
      for (const g of groups) {
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        if (g.kind === "full") {
          const bs = Math.max(1, Math.trunc(g.blockSize || 1));
          const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
          stepBlocks += cnt * Math.max(0, cdiv(need, bs) - sh);
        } else if (g.kind === "swa") {
          const bs = Math.max(1, Math.trunc(g.blockSize || 1));
          const win = Math.max(1, Math.trunc(g.window || 1));
          const alloc = cdiv(need, bs);
          const skipped = Math.floor(Math.max(0, proc - win + 1) / bs);
          stepBlocks += cnt * Math.max(0, alloc - skipped);
        } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
          stepBlocks += cnt * Math.max(0, Math.trunc(g.blocks || 0));
        }
      }
      return stepBlocks;
    }

    let multiChunkPeak = 0;
    const chunks = totalChunks;
    const lastChunkLen = totalChunks > 0
      ? (fullPrompt - (cachedTokens + (totalChunks - 1) * stepBudget)) : 0;
    if (totalChunks <= 4096) {
      for (let k = 1; k <= totalChunks; k++) {
        const b = evalChunkAt(k);
        if (b > multiChunkPeak) multiChunkPeak = b;
      }
    } else {
      // 超长输入 + 小 stepBudget：首段（覆盖 SWA 进入稳态前）与末段（含最大 full + 末 chunk 周期波峰）必包络全局峰值
      let maxBs = 1;
      let maxWin = 1;
      for (const g of groups) {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        if (bs > maxBs) maxBs = bs;
        if (g.kind === "swa") {
          const win = Math.max(1, Math.trunc(g.window || 1));
          if (win > maxWin) maxWin = win;
        }
      }
      const headEnd = Math.min(totalChunks, Math.min(512, cdiv(maxWin, stepBudget) + 3) + Math.min(maxBs, 256) + 2);
      const tailStart = Math.max(headEnd + 1, totalChunks - Math.max(maxBs, 256) - 2);
      for (let k = 1; k <= headEnd; k++) {
        const b = evalChunkAt(k);
        if (b > multiChunkPeak) multiChunkPeak = b;
      }
      for (let k = tailStart; k <= totalChunks; k++) {
        const b = evalChunkAt(k);
        if (b > multiChunkPeak) multiChunkPeak = b;
      }
    }

    // Async Decode-1 瞬时峰值（最后一个 prefill chunk 仍在飞，尚未释放其窗口块）
    const d1Need = mml > 0 ? Math.min(mml, fullPrompt + 2 * spec) : (fullPrompt + 2 * spec);
    const d1Proc = asyncOn ? Math.max(0, fullPrompt - lastChunkLen) : Math.max(0, fullPrompt - 1);
    let decode1Peak = 0;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        decode1Peak += cnt * Math.max(0, cdiv(d1Need, bs) - sh);
      } else if (g.kind === "swa") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const win = Math.max(1, Math.trunc(g.window || 1));
        const alloc = cdiv(d1Need, bs);
        const skipped = Math.floor(Math.max(0, d1Proc - win + 1) / bs);
        decode1Peak += cnt * Math.max(0, alloc - skipped);
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        decode1Peak += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    return {
      check1: check1,
      check2: check2,
      multi_chunk_peak: multiChunkPeak,
      decode1_peak: decode1Peak,
      required: Math.max(check1, check2, multiChunkPeak),
      shared: shared,
      chunks: chunks,
    };
  }

  /** 按给定准入块数与三档持有块数（锯齿峰 / 终态 / 起始）求解并发三元组（per-rank，扣除 null_block 后）。 */
  function solveConcurrencyTiers(usableBlocks, admReq, shared, lifetimeStats, mnsPerRank) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const R = Math.max(0, Math.trunc(admReq || 0));
    const S = Math.max(0, Math.trunc(shared || 0));
    const mns = Math.max(0, Math.trunc(mnsPerRank || 0));
    const hPeak = Math.max(0, Math.trunc(lifetimeStats.peak_held || 0));
    const hEnd = Math.max(0, Math.trunc(lifetimeStats.end_held || 0));
    const hStart = Math.max(0, Math.trunc(lifetimeStats.start_held || 0));

    function calcRaw(h, lifetimeCapH) {
      if (h <= 0) {
        return (U >= R + S) ? mns : 0;
      }
      if (U < R + S || U < h + S) return 0;
      const byAdm = 1 + (U - R - S) / h;
      const capH = Math.max(h, lifetimeCapH || h);
      const byLife = (U - S) / capH;
      return Math.max(0, Math.min(byAdm, byLife));
    }

    const rawSafe = calcRaw(hPeak, hPeak);
    const rawSteady = calcRaw(hEnd, hEnd);
    // Wave-1 准入波峰：准入阶段已入场请求占 hStart，但全生命周期仍不能超过锯齿峰 ⌊(U-S)/hPeak⌋
    const rawWave1 = calcRaw(hStart, hPeak);

    const capMns = (raw) => Math.max(0, mns > 0 ? Math.min(mns, Math.floor(raw)) : Math.floor(raw));
    return {
      raw_sawtooth_safe: roundN(rawSafe, 4),
      eff_sawtooth_safe: capMns(rawSafe),
      raw_steady_end: roundN(rawSteady, 4),
      eff_steady_end: capMns(rawSteady),
      raw_admission_wave1: roundN(rawWave1, 4),
      eff_admission_wave1: capMns(rawWave1),
      peak_held: hPeak,
      end_held: hEnd,
      start_held: hStart,
      peak_context_len: lifetimeStats.peak_context_len || 0,
      sawtooth_delta: lifetimeStats.sawtooth_delta || 0,
    };
  }

  /** 二分精确求解单请求「可容纳最长 token」：满足 Check ① 准入块 ≤ usableBlocks 且 held(L) ≤ usableBlocks，
   *  且不超过 max_model_len（解决 V4 / V4.1 / SWA+Full / LinearHybrid 用 num_blocks×block_size 严重失真问题）。 */
  function solveMaxSingleSeqLen(groups, usableBlocks, opts) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const o = opts || {};
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));

    if (!groups || !groups.length || U <= 0) {
      return { max_tokens: 0, check1_blocks: 0, held_blocks: 0, capped_by_max_model_len: false };
    }

    let maxBs = 1;
    for (const g of groups) {
      if (g.blockSize && g.blockSize > maxBs) maxBs = Math.trunc(g.blockSize);
    }
    const upperBound = mml > 0 ? mml : Math.min(16777216, U * maxBs);

    function fits(L) {
      if (L <= 0) return true;
      let check1 = admOverheadDelta;
      for (const g of groups) {
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        if (g.kind === "full") {
          check1 += cnt * cdiv(L, Math.max(1, Math.trunc(g.blockSize || 1)));
        } else if (g.kind === "swa") {
          check1 += cnt * swaAdmissionBlocks(L, g.blockSize, g.window, inFlightCap, mml);
        } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
          check1 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
        }
      }
      if (check1 > U) return false;
      const held = evalGroupsHeldAt(groups, L, spec, asyncOn, 0).total;
      return held <= U;
    }

    if (!fits(1)) {
      return { max_tokens: 0, check1_blocks: U + 1, held_blocks: U + 1, capped_by_max_model_len: false };
    }
    let lo = 1;
    let hi = upperBound;
    if (fits(hi)) {
      lo = hi;
    } else {
      while (lo < hi) {
        const mid = Math.floor((lo + hi + 1) / 2);
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
      }
    }

    let check1AtLo = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") check1AtLo += cnt * cdiv(lo, Math.max(1, Math.trunc(g.blockSize || 1)));
      else if (g.kind === "swa") check1AtLo += cnt * swaAdmissionBlocks(lo, g.blockSize, g.window, inFlightCap, mml);
      else if (g.kind === "circular_state" || g.kind === "fixed_overhead") check1AtLo += cnt * Math.max(0, Math.trunc(g.blocks || 0));
    }
    const heldAtLo = evalGroupsHeldAt(groups, lo, spec, asyncOn, 0).total;

    return {
      max_tokens: lo,
      check1_blocks: check1AtLo,
      held_blocks: heldAtLo,
      capped_by_max_model_len: Boolean(mml > 0 && lo >= mml),
    };
  }

  /** P 节点（kv_producer）Prefill 完成后待传输常驻块数：
   *  scheduler.py:2863-2874 (remove_skipped_blocks(L_p)) + pull_scheduler.py:672-722 (delay_free_blocks=True)。
   *  P 侧无 output_len、无 decode +2*spec；SWA 组已回收滑窗外块，仅保留窗口内块。 */
  function evalPrefillResidentBlocks(groups, promptLen, sharedPrefixLen) {
    const pLen = Math.max(0, Math.trunc(promptLen || 0));
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    let total = 0;
    let shared = 0;
    let fullBlocks = 0;
    let swaBlocks = 0;
    let stateBlocks = 0;
    let overheadBlocks = 0;
    for (const g of groups || []) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        const alloc = pLen > 0 ? cdiv(pLen, bs) : 0;
        const priv = cnt * Math.max(0, alloc - sh);
        shared += cnt * sh;
        fullBlocks += priv;
        total += priv;
      } else if (g.kind === "swa") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const win = Math.max(1, Math.trunc(g.window || 1));
        const alloc = pLen > 0 ? cdiv(pLen, bs) : 0;
        const skipped = Math.floor(Math.max(0, pLen - win + 1) / bs);
        const held = cnt * Math.max(0, alloc - skipped);
        swaBlocks += held;
        total += held;
      } else if (g.kind === "circular_state") {
        const b = cnt * Math.max(0, Math.trunc(g.blocks || 0));
        stateBlocks += b;
        total += b;
      } else if (g.kind === "fixed_overhead") {
        const b = cnt * Math.max(0, Math.trunc(g.blocks || 0));
        overheadBlocks += b;
        total += b;
      }
    }
    return {
      total: total,
      shared: shared,
      full_blocks: fullBlocks,
      swa_blocks: swaBlocks,
      state_blocks: stateBlocks,
      overhead_blocks: overheadBlocks,
    };
  }

  /** D 节点（kv_consumer）WAITING_FOR_REMOTE_KVS 远端 KV 接收准入块数：
   *  scheduler.py:1026-1029, 1134-1171 (load_kv_async=True, num_new_tokens=0, lookahead=0)
   *  + single_type_kv_cache_manager.py:235-246, 324-363 (按 total_computed=L_ext 跳过越窗 SWA)。 */
  function evalDecodeRemoteAdmBlocks(groups, promptLen, extComputedLen, sharedPrefixLen) {
    const pLen = Math.max(0, Math.trunc(promptLen || 0));
    const extLen = Math.max(0, Math.trunc(extComputedLen !== undefined ? extComputedLen : pLen));
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    let total = 0;
    let shared = 0;
    let fullBlocks = 0;
    let swaBlocks = 0;
    let stateBlocks = 0;
    let overheadBlocks = 0;
    for (const g of groups || []) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        const alloc = extLen > 0 ? cdiv(extLen, bs) : 0;
        const priv = cnt * Math.max(0, alloc - sh);
        shared += cnt * sh;
        fullBlocks += priv;
        total += priv;
      } else if (g.kind === "swa") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const win = Math.max(1, Math.trunc(g.window || 1));
        const alloc = extLen > 0 ? cdiv(extLen, bs) : 0;
        const skipped = Math.floor(Math.max(0, extLen - win + 1) / bs);
        const kept = cnt * Math.max(0, alloc - skipped);
        swaBlocks += kept;
        total += kept;
      } else if (g.kind === "circular_state") {
        const b = cnt * Math.max(0, Math.trunc(g.blocks || 0));
        stateBlocks += b;
        total += b;
      } else if (g.kind === "fixed_overhead") {
        const b = cnt * Math.max(0, Math.trunc(g.blocks || 0));
        overheadBlocks += b;
        total += b;
      }
    }
    return {
      total: total,
      shared: shared,
      full_blocks: fullBlocks,
      swa_blocks: swaBlocks,
      state_blocks: stateBlocks,
      overhead_blocks: overheadBlocks,
    };
  }

  function binarySearchMaxSeq(upperBound, fitsFn) {
    if (upperBound < 1 || !fitsFn(1)) return 0;
    if (fitsFn(upperBound)) return upperBound;
    let lo = 1;
    let hi = upperBound;
    while (lo < hi) {
      const mid = Math.floor((lo + hi + 1) / 2);
      if (fitsFn(mid)) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  /** 分别二分求解 PD 分离模式下 P 节点与 D 节点的单请求「可容纳最长 token」。 */
  function solveMaxSingleSeqLenPD(groups, usableBlocks, opts) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const o = opts || {};
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const mnbts = Math.max(0, Math.trunc(o.mnbts || 0));
    const draftSlots = Math.max(0, Math.trunc(o.draftSlots || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));
    const needTruncate = Boolean(o.needTruncate);

    if (!groups || !groups.length || U <= 0) {
      const empty = { max_tokens: 0, adm_blocks: 0, held_blocks: 0, capped_by_max_model_len: false };
      return { prefill: empty, decode: Object.assign({}, empty) };
    }

    let maxBs = 1;
    for (const g of groups) {
      if (g.blockSize && g.blockSize > maxBs) maxBs = Math.trunc(g.blockSize);
    }
    const upperBound = mml > 0 ? mml : Math.min(16777216, U * maxBs);

    // P 节点: 满足 P_adm(L_p) <= U 且 P_held(L_p) <= U
    function pMetrics(L) {
      const effL = (needTruncate && L > 1) ? (L - 1) : L;
      const adm = evalAdmissionAndChunkPeak(groups, effL, 0, {
        inFlightCap, maxModelLen: mml, mnbts, draftSlots, spec, asyncOn,
        runningDecodes: 0, admOverheadDelta,
      }).required;
      const held = evalPrefillResidentBlocks(groups, effL, 0).total;
      return { adm, held };
    }
    const pMax = binarySearchMaxSeq(upperBound, (L) => {
      const m = pMetrics(L);
      return m.adm <= U && m.held <= U;
    });
    const pAtMax = pMax > 0 ? pMetrics(pMax) : { adm: U + 1, held: U + 1 };

    // D 节点: 满足 D_adm(L) <= U 且 decode held(L) <= U (无 SWA 准入峰挤压)
    function dMetrics(L) {
      const extL = (needTruncate && L > 1) ? (L - 1) : L;
      const adm = evalDecodeRemoteAdmBlocks(groups, L, extL, 0).total;
      const held = evalGroupsHeldAt(groups, L, spec, asyncOn, 0).total;
      return { adm, held };
    }
    const dMax = binarySearchMaxSeq(upperBound, (L) => {
      const m = dMetrics(L);
      return m.adm <= U && m.held <= U;
    });
    const dAtMax = dMax > 0 ? dMetrics(dMax) : { adm: U + 1, held: U + 1 };

    return {
      prefill: {
        max_tokens: pMax,
        adm_blocks: pAtMax.adm,
        held_blocks: pAtMax.held,
        capped_by_max_model_len: Boolean(mml > 0 && pMax >= mml),
      },
      decode: {
        max_tokens: dMax,
        adm_blocks: dAtMax.adm,
        held_blocks: dAtMax.held,
        capped_by_max_model_len: Boolean(mml > 0 && dMax >= mml),
      },
    };
  }

  /** 采样 D 节点生成全过程（L_in → L_in + L_out）单请求 KV 块占用曲线（用于图表展示锯齿/阶梯趋势）。 */
  function sampleDecodeLifetimeCurve(groups, prompt, output, spec, asyncOn, peakCtx) {
    if (!groups || !groups.length) return [];
    const p = Math.max(0, Math.trunc(prompt || 0));
    const o = Math.max(0, Math.trunc(output || 0));
    if (p + o <= 0) return [];
    const startCtx = Math.max(1, p);
    const endCtx = startCtx + o;
    let minBs = 128;
    for (const g of groups) {
      if ((g.kind === "full" || g.kind === "swa") && g.blockSize > 0) {
        minBs = Math.min(minBs, Math.trunc(g.blockSize));
      }
    }
    const pts = new Set([startCtx, endCtx]);
    const nGrid = o > 0 ? 24 : 0;
    for (let i = 1; i < nGrid; i++) {
      pts.add(startCtx + Math.round((o * i) / nGrid));
    }
    const pk = Math.trunc(peakCtx || 0);
    if (pk >= startCtx && pk <= endCtx) {
      pts.add(pk);
      const half = Math.max(1, Math.floor(minBs / 2));
      for (const delta of [-minBs, -half, -1, 1, half]) {
        const c = pk + delta;
        if (c >= startCtx && c <= endCtx) pts.add(c);
      }
    }
    const sorted = Array.from(pts).sort((a, b) => a - b);
    return sorted.map((ctx) => ({
      ctx,
      held: evalGroupsHeldAt(groups, ctx, spec, asyncOn, 0).total,
      is_peak: ctx === pk,
    }));
  }

  /** 按给定输入长度评估一次 P/D 并发（供 solvePDConcurrency 与 length_sweep 共用，不重复二分最长序列）。 */
  function evalPDMetricsForPrompt(groups, U, prompt, opts) {
    const o = opts || {};
    const output = Math.max(0, Math.trunc(o.outputLen || 0));
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const mnbts = Math.max(0, Math.trunc(o.mnbts || 0));
    const draftSlots = Math.max(0, Math.trunc(o.draftSlots || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));
    const needTruncate = Boolean(o.needTruncate);

    const effPrompt = (needTruncate && prompt > 1) ? (prompt - 1) : prompt;
    const pAdmInfo = evalAdmissionAndChunkPeak(groups || [], effPrompt, 0, {
      inFlightCap, maxModelLen: mml, mnbts, draftSlots, spec, asyncOn,
      runningDecodes: 0, admOverheadDelta,
    });
    const pRes = evalPrefillResidentBlocks(groups || [], effPrompt, 0);
    const pAdm = pAdmInfo.required;
    const pHeld = pRes.total;
    let pFitRank = 0;
    if (U > 0 && effPrompt > 0 && pHeld > 0 && U >= pAdm && U >= pHeld) {
      pFitRank = Math.max(0, Math.min(1 + Math.floor((U - pAdm) / pHeld), Math.floor(U / pHeld)));
    }

    const extComputed = (needTruncate && prompt > 1) ? (prompt - 1) : prompt;
    const dAdmInfo = evalDecodeRemoteAdmBlocks(groups || [], prompt, extComputed, 0);
    const dAdm = dAdmInfo.total;
    const fullCtx = prompt + output;
    const life = (groups && groups.length && fullCtx > 0)
      ? evalDecodeLifetimeStats(groups, prompt, output, spec, asyncOn, 0)
      : { start_held: 0, end_held: 0, peak_held: 0, peak_context_len: fullCtx, sawtooth_delta: 0 };
    const dPeak = life.peak_held;
    let dKvRank = 0;
    if (U > 0 && fullCtx > 0 && dPeak > 0 && U >= dAdm && U >= dPeak) {
      dKvRank = Math.max(0, Math.min(1 + Math.floor((U - dAdm) / dPeak), Math.floor(U / dPeak)));
    }
    return {
      effPrompt, pAdmInfo, pRes, pAdm, pHeld, pFitRank,
      extComputed, dAdmInfo, dAdm, life, dKvRank,
    };
  }

  /** 生成典型输入长度档位上的 P/D 并发衰减曲线（供长度-并发敏感度折线图展示）。 */
  function samplePDLengthSweep(groups, U, opts) {
    const o = opts || {};
    const dpEff = Math.max(1, Math.trunc(o.dp || 1));
    const prompt = Math.max(0, Math.trunc(o.inputLen || 0));
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const buckets = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
    const cap = mml > 0 ? mml : 1048576;
    const cands = new Set();
    for (const b of buckets) {
      if (b <= cap) cands.add(b);
    }
    if (prompt > 0) cands.add(prompt);
    if (!cands.size && cap > 0) cands.add(cap);
    let sorted = Array.from(cands).sort((a, b) => a - b);
    if (sorted.length > 9) {
      const picked = new Set([sorted[0], sorted[sorted.length - 1]]);
      if (prompt > 0) picked.add(prompt);
      for (let i = 1; i < 8; i++) {
        picked.add(sorted[Math.round(((sorted.length - 1) * i) / 8)]);
      }
      sorted = Array.from(picked).sort((a, b) => a - b);
    }
    return sorted.map((L) => {
      const m = evalPDMetricsForPrompt(groups, U, L, o);
      return {
        input_len: L,
        prefill_per_rank: m.pFitRank,
        prefill_total: m.pFitRank * dpEff,
        decode_per_rank: m.dKvRank,
        decode_total: m.dKvRank * dpEff,
        is_current: L === prompt,
      };
    });
  }

  /** PD 分离模式下的 P 节点（kv_producer）与 D 节点（kv_consumer）最大并发统一求解。
   *  D 节点 token 预算上限仅作为参考返回，不封顶 D 节点最大并发。 */
  function solvePDConcurrency(groups, usableBlocks, opts) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const o = opts || {};
    const dpEff = Math.max(1, Math.trunc(o.dp || 1));
    const prompt = Math.max(0, Math.trunc(o.inputLen || 0));
    const output = Math.max(0, Math.trunc(o.outputLen || 0));
    const mnbts = Math.max(0, Math.trunc(o.mnbts || 0));
    const draftSlots = Math.max(0, Math.trunc(o.draftSlots || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const needTruncate = Boolean(o.needTruncate);

    const cur = evalPDMetricsForPrompt(groups || [], U, prompt, o);
    const {
      effPrompt, pAdmInfo, pRes, pAdm, pHeld, pFitRank,
      extComputed, dAdmInfo, dAdm, life, dKvRank,
    } = cur;
    const stepBudget = mnbts > 0 ? Math.max(1, mnbts - draftSlots) : effPrompt;
    const chunksPerReq = (effPrompt > 0 && stepBudget > 0) ? cdiv(effPrompt, stepBudget) : 0;
    const singleStepBatchCap = (effPrompt > 0 && stepBudget >= effPrompt) ? Math.floor(stepBudget / effPrompt) : 0;

    const fullCtx = prompt + output;
    const dPeak = life.peak_held;
    const dEnd = life.end_held;
    const dStart = life.start_held;
    const steadyEndRank = (U > 0 && fullCtx > 0 && dEnd > 0 && U >= dAdm && U >= dEnd)
      ? Math.max(0, Math.min(1 + Math.floor((U - dAdm) / dEnd), Math.floor(U / dEnd)))
      : 0;
    const wave1Rank = (U > 0 && fullCtx > 0 && dStart > 0 && dPeak > 0 && U >= dAdm && U >= dStart)
      ? Math.max(0, Math.min(1 + Math.floor((U - dAdm) / dStart), Math.floor(U / dPeak)))
      : 0;
    const decodeStepTokenCost = 1 + spec + draftSlots;
    const tokenBudgetCapPerRank = mnbts > 0 ? Math.floor(mnbts / decodeStepTokenCost) : 0;

    const singleMaxPD = solveMaxSingleSeqLenPD(groups || [], U, o);
    const lifetimeCurve = sampleDecodeLifetimeCurve(groups || [], prompt, output, spec, asyncOn, life.peak_context_len);
    const lengthSweep = samplePDLengthSweep(groups || [], U, o);

    return {
      prefill: {
        prompt_tokens: prompt,
        effective_prompt_tokens: effPrompt,
        truncated: Boolean(needTruncate && prompt > 1),
        check1_blocks: pAdmInfo.check1,
        check2_blocks: pAdmInfo.check2,
        multi_chunk_peak_blocks: pAdmInfo.multi_chunk_peak,
        admission_required_blocks: pAdm,
        resident_held_blocks: pHeld,
        resident_detail: {
          full_blocks: pRes.full_blocks,
          swa_blocks: pRes.swa_blocks,
          state_blocks: pRes.state_blocks,
          overhead_blocks: pRes.overhead_blocks,
        },
        chunks_per_request: chunksPerReq,
        step_budget: stepBudget,
        single_step_batch_cap: singleStepBatchCap,
        blocks_fit_per_rank: pFitRank,
        total_concurrency: pFitRank * dpEff,
        single_max_tokens: singleMaxPD.prefill.max_tokens,
        single_max_detail: singleMaxPD.prefill,
      },
      decode: {
        prompt_tokens: prompt,
        output_tokens: output,
        final_context_tokens: Math.max(1, prompt) + output,
        ext_computed_tokens: extComputed,
        remote_adm_blocks: dAdm,
        remote_adm_detail: {
          full_blocks: dAdmInfo.full_blocks,
          swa_blocks: dAdmInfo.swa_blocks,
          state_blocks: dAdmInfo.state_blocks,
          overhead_blocks: dAdmInfo.overhead_blocks,
        },
        start_held_blocks: dStart,
        end_held_blocks: dEnd,
        peak_held_blocks: dPeak,
        peak_context_len: life.peak_context_len,
        sawtooth_delta: life.sawtooth_delta,
        decode_step_token_cost: decodeStepTokenCost,
        kv_blocks_fit_per_rank: dKvRank,
        token_budget_cap_per_rank: tokenBudgetCapPerRank,
        blocks_fit_per_rank: dKvRank,
        total_concurrency: dKvRank * dpEff,
        steady_end_concurrency: steadyEndRank * dpEff,
        admission_wave1_concurrency: wave1Rank * dpEff,
        single_max_tokens: singleMaxPD.decode.max_tokens,
        single_max_detail: singleMaxPD.decode,
        lifetime_curve: lifetimeCurve,
      },
      length_sweep: lengthSweep,
    };
  }

  KVC.poolSolver = {
    gcd, lcm,
    needSlotTokens, processedTokens, swaGroupHeld, swaAdmissionBlocks,
    buildV4Groups, buildV41Groups, buildLinearOrSwaGroups,
    evalGroupsHeldAt, evalDecodeLifetimeStats, evalAdmissionAndChunkPeak,
    solveConcurrencyTiers, solveMaxSingleSeqLen,
    evalPrefillResidentBlocks, evalDecodeRemoteAdmBlocks,
    solveMaxSingleSeqLenPD, solvePDConcurrency,
  };
})(globalThis);
