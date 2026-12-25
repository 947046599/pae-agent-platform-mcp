/* layout_v4.js — 移植自 kv-cache-analyse/scripts/kvcap/layout_v4.py
   DeepSeek-V4 分层结构 KV 布局(compress_ratios 驱动)+ checkpoint 逐模块权重推导。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, dget } = KVC.util;

  // DSV4_BLOCK_SIZES[block_size] = [[mla, swa, c4_state, c128_state], [pad1, pad2]]
  // 仅 32/64/128 有效。三张表对应 vllm-ascend get_dsv4_block_sizes():
  //   base      —— A2/A3(非 950),main MLA 固定 bf16 页 32,768 @bs32
  //   A5(fv8)   —— 950PR/950DT + DSV4_COMPRESSED_CACHE(默认),main fp8 页 19,456
  //   A5_BF16   —— 950 上显式 bf16 KV(--kv-cache-dtype bf16),main 页回到 32,768
  // pad1 = indexer / c4-indexer-state 页;pad2 = main MLA / SWA / c4·c128 状态页。
  const DSV4_BLOCK_SIZES = {
    32: [[32, 32, 2, 8], [4160, 32768]],
    64: [[64, 64, 4, 16], [8320, 65536]],
    128: [[128, 128, 8, 32], [16640, 131072]],
  };
  const DSV4_BLOCK_SIZES_A5 = {
    32: [[32, 32, 2, 4], [4224, 19456]],
    64: [[64, 64, 4, 8], [8448, 38912]],
    128: [[128, 128, 8, 16], [16896, 77824]],
  };
  const DSV4_BLOCK_SIZES_A5_BF16 = {
    32: [[32, 32, 2, 4], [4224, 32768]],
    64: [[64, 64, 4, 8], [8448, 65536]],
    128: [[128, 128, 8, 16], [16896, 131072]],
  };

  /** 选 DSV4 页表。kvCacheDtype: 'auto' | 'fp8' | 'bf16'。
   *  A5: auto/fp8 → 压缩表;bf16 → A5_BF16。非 A5: 恒用 base(A2/A3 主 KV 固定 bf16)。 */
  function dsv4BlockSizes(blockSize, deviceFamily, kvCacheDtype) {
    // 显式 --block-size ∈ [32,64,128] 保留;缺失/非法 → 32。
    const bs = (blockSize === 32 || blockSize === 64 || blockSize === 128) ? blockSize : 32;
    const fam = String(deviceFamily || "").toUpperCase();
    const dtype = String(kvCacheDtype || "auto").toLowerCase();
    let table = DSV4_BLOCK_SIZES;
    if (fam === "A5") table = dtype === "bf16" ? DSV4_BLOCK_SIZES_A5_BF16 : DSV4_BLOCK_SIZES_A5;
    return table[bs] || null;
  }

  /** 量化 → 每模块的字节口径。返回 null = 该量化没有结构模型(走 marketed fallback)。
   *  attnC 用 attention 量化;routed/shared experts 用 expert 量化(可与 attention 不同,
   *  例如 0731:fp8 权重 + FP4 experts)。 */
  function v4QuantModuleSpec(quantization, expertDtype) {
    const norm = (q) => String(q || "").toLowerCase().replace(/[^a-z0-9+]/g, "");
    const q = norm(quantization);
    const ed = norm(expertDtype || q);
    function one(s) {
      // fp4+fp8 混合:attention 走 fp8、experts 走 fp4。必须先于单 fp4 判断。
      if (s.includes("fp4+fp8") || s.includes("fp4fp8") || s.includes("mixedfp4fp8")) return "mixed";
      if (s.includes("fp4") || s.includes("w4a4")) return "fp4";
      if (s.includes("fp8")) return "fp8";
      if (s.includes("w8a8") || s.includes("int8")) return "w8a8";
      // w4a8 / bf16 也走同一套逐模块结构(表与 weight 都是同一口径,不再有 marketed 回退表)
      if (s.includes("w4a8") || s.includes("int4")) return "w4a8";
      if (s.includes("bf16") || s.includes("bfloat16")) return "bf16";
      return null;
    }
    const attnKind = one(q);
    const expertKind = one(ed);
    if (attnKind === "mixed") {
      return { attn: "fp8", expert: (expertKind && expertKind !== "mixed") ? expertKind : "fp4" };
    }
    if (!attnKind) return null;
    if (expertKind === "mixed") return { attn: attnKind, expert: "fp4" };
    if (!expertKind) return null;
    return { attn: attnKind, expert: expertKind };
  }

  /** Checkpoint 逐模块 per-rank 权重。支持 w8a8 / fp8 / w4a8 / fp4 / bf16,
   *  attention 与 experts 可分别取不同量化。缺 dims 或未知量化 → null(走 marketed)。
   *  PP stage:调用方传切片视图(compress_ratios 已切、非末级 mtp=0);
   *  emb 首级、lm_head 末级由 stageFirst/stageLast 摆位。 */

  /** vllm/v1/core/kv_cache_utils.py:1588 _approximate_gcd 对译。 */
  function approximateGcd(values, lowerBound) {
    const minD = Math.max(1, lowerBound !== null && lowerBound !== undefined ? lowerBound : 1);
    const maxD = Math.max(...values);
    if (minD > maxD) return minD;
    let bestD = minD, bestPad = null;
    for (let d = minD; d <= maxD; d++) {
      let pad = 0;
      for (const x of values) pad += (d - (x % d)) % d;
      if (bestPad === null || pad < bestPad || (pad === bestPad && d > bestD)) {
        bestPad = pad; bestD = d;
      }
    }
    return bestD;
  }

  function v4kvLayout(profile, defaults, blockSize, seqLen, opts) {
    if (opts === undefined) opts = {};
    const maxNumBatchedTokens = "maxNumBatchedTokens" in opts ? opts.maxNumBatchedTokens : null;
    const maxModelLen = "maxModelLen" in opts ? opts.maxModelLen : null;
    const runtimeSpecTokens = opts.runtimeSpecTokens || 0;
    const deviceFamily = "deviceFamily" in opts ? opts.deviceFamily : null;
    const kvCacheDtype = "kvCacheDtype" in opts ? opts.kvCacheDtype : "auto";

    const compressRatios = dget(profile, "compress_ratios", null);
    if (!compressRatios || compressRatios.length === 0) return null;
    const headDim = Math.trunc(dget(profile, "head_dim", null) || 0);
    const window = Math.trunc(dget(profile, "sliding_window", null) || 128);
    const indexHeadDim = Math.trunc(dget(profile, "index_head_dim", null) || 128);
    // checkpoint 的 compress_ratios 比 num_hidden_layers 多出的条目 = draft/MTP 层数
    // (普通 MTP 1 条;0731 的 DSpark 3 条)。spec 关闭时 draft 层不建 KV。
    // PP 分 stage 时切片会丢掉尾部条目,由 pp.stageViews 用 _pp_draft_layers 带过来。
    const nHidden = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
    const _ppDraft = dget(profile, "_pp_draft_layers", null);
    const draftLayersCfg = (_ppDraft !== null && _ppDraft !== undefined)
      ? Math.trunc(_ppDraft)
      : ((nHidden > 0 && compressRatios.length > nHidden) ? compressRatios.length - nHidden : 0);
    const mtpLayers = runtimeSpecTokens > 0
      ? (draftLayersCfg || Math.trunc(dget(profile, "mtp_num_layers", null) || 0)) : 0;

    const bsizes = dsv4BlockSizes(blockSize, deviceFamily, kvCacheDtype);
    if (!bsizes || !headDim) return null;
    const [mlaBlock, swaBlock, c4Block, c128Block] = bsizes[0];
    const [pad1, pad2] = bsizes[1];

    const ratios = compressRatios.slice();
    const L = seqLen;

    const mnbts = maxNumBatchedTokens
      || Math.trunc(dget(defaults, "v4_max_num_batched_tokens", 8192));
    const asyncOn = opts.asyncScheduling === null || opts.asyncScheduling === undefined
      ? true : Boolean(opts.asyncScheduling);
    // 在飞 token 窗口 = asyncDepth × max_num_batched_tokens（与 evaluate.js evalV4Branch 口径统一）
    const asyncDepth = Math.max(1, Math.trunc(
      "asyncDepth" in opts && opts.asyncDepth !== null && opts.asyncDepth !== undefined
        ? opts.asyncDepth : (asyncOn ? 2 : 1)));
    const inFlight = asyncDepth * mnbts;

    const LAdmission = Math.trunc(maxModelLen || seqLen || 0);

    const nR0 = ratios.filter((r) => r === 0).length;
    const nR4 = ratios.filter((r) => r === 4).length;
    const nR128 = ratios.filter((r) => r === 128).length;
    const nAll = nR0 + nR4 + nR128;
    const nCompressed = nR4 + nR128;

    // --- 每 spec page_size_bytes（V4 一律取页表 pad，不再按 head_dim×dtype 推算）---
    // pad2 已经是芯片/精度相关的实际页（A2 bf16 32,768；A5 fp8 19,456；A5 bf16 32,768）。
    const mainMlaPage = pad2;
    const indexerPage = pad1;
    const swaPage = pad2;
    const c4CompPage = pad2;
    const c4IndexerStatePage = pad1;
    const c128CompPage = pad2;

    // --- pool_bpb(packed-tuple stride) ---
    // 层元组数：按 vLLM 的真实布局算——
    //   阶段 1：gcd 输入 = [c4, c128, 全部 SWA 层(主层 + draft), c4 状态, c128 状态]
    //   阶段 2：SWA 按 d 切成 cdiv(nAll,d) 个子组；名字含 mtp 的 draft 层从桶中抽出，
    //          最后 num_layer_tuples = max(普通桶) + draft 层数。
    // spec 关闭时 draft 层不建 KV，沿用只对主层算 gcd 的旧口径。
    const mainRatios = nHidden > 0 ? ratios.slice(0, nHidden) : ratios;
    const tR4 = mainRatios.filter((r) => r === 4).length;
    const tR128 = mainRatios.filter((r) => r === 128).length;
    let numLayerTuples;
    if (mtpLayers > 0) {
      const nAllLayers = mainRatios.length + mtpLayers;
      const perGroup = [tR4, tR128, nAllLayers, tR4, tR128];
      const d = approximateGcd(perGroup, perGroup[0]) || 1;
      const numTupleGroups = Math.max(1, cdiv(nAllLayers, d));
      let maxNormalBucket = Math.max(tR4, tR128);
      for (let g = 0; g < numTupleGroups; g++) {
        let layers = 0;
        let mtpInGroup = 0;
        for (let idx = g; idx < nAllLayers; idx += numTupleGroups) {
          layers += 1;
          if (idx >= nAllLayers - mtpLayers) mtpInGroup += 1;
        }
        maxNormalBucket = Math.max(maxNormalBucket, layers - mtpInGroup);
      }
      numLayerTuples = maxNormalBucket + mtpLayers;
    } else {
      const perGroup = [tR4, tR128, mainRatios.length, tR4, tR128];
      numLayerTuples = approximateGcd(perGroup, perGroup[0]);
    }
    numLayerTuples = Math.trunc(dget(defaults, "v4_num_layer_tuples", null) || numLayerTuples);
    const layerTuplePageBytes = mainMlaPage + indexerPage;
    const poolBpb = layerTuplePageBytes * numLayerTuples;

    // --- 双占用口径:admission(@max_model_len)与 typical(@seq) ---
    function _mlaBlocks(Lv, cr) { return Lv ? cdiv(Lv, mlaBlock * cr) : 0; }
    function _swaBlocksAdm(Lv, win, blk) { return Lv ? cdiv(Math.min(win - 1 + inFlight, Lv), blk) + 1 : 0; }
    function _swaBlocksTyp(Lv, win, blk) { return Lv ? cdiv(Math.min(win, Lv), blk) + 1 : 0; }

    const La = LAdmission;
    const gMlaA = nCompressed ? Math.max(_mlaBlocks(La, 4), _mlaBlocks(La, 128)) : 0;
    const gSwaA = _swaBlocksAdm(La, window, swaBlock);
    const coff4 = 2; const c4Window = coff4 * 4; const c128Window = 1 * 128;
    const gC4A = nR4 ? _swaBlocksAdm(La, c4Window, c4Block) : 0;
    const gC128A = nR128 ? _swaBlocksAdm(La, c128Window, c128Block) : 0;
    const numBlocksPerRequest = gMlaA + gSwaA + gC4A + gC128A;

    const Lt = seqLen;
    const gMlaT = nCompressed ? Math.max(_mlaBlocks(Lt, 4), _mlaBlocks(Lt, 128)) : 0;
    const gSwaT = _swaBlocksTyp(Lt, window, swaBlock);
    const gC4T = nR4 ? _swaBlocksTyp(Lt, c4Window, c4Block) : 0;
    const gC128T = nR128 ? _swaBlocksTyp(Lt, c128Window, c128Block) : 0;
    const typicalNumBlocksPerRequest = gMlaT + gSwaT + gC4T + gC128T;

    // --- nbpr_vllm(6-group 口径,legacy audit) ---
    const g0Max = nR4 ? _mlaBlocks(La, 4) : 0;
    const g1Max = nR128 ? _mlaBlocks(La, 128) : 0;
    const g2Max = _swaBlocksAdm(La, window, swaBlock);
    const g3Max = g2Max;
    const g4Max = gC4A;
    const g5Max = gC128A;
    const g0Page = nR4 * mainMlaPage + nR4 * indexerPage;
    const g1Page = nR128 * mainMlaPage;
    const swaSplit = numLayerTuples ? cdiv(nAll, numLayerTuples) : 1;
    const g2Page = (Math.floor(nAll / swaSplit) + (nAll % swaSplit ? 1 : 0)) * swaPage;
    const g3Page = Math.floor(nAll / swaSplit) * swaPage;
    const g4Page = nR4 * c4CompPage + nR4 * c4IndexerStatePage;
    const g5Page = nR128 * c128CompPage;
    const vllmGroups = [
      [g0Max, g0Page], [g1Max, g1Page],
      [g2Max, g2Page], [g3Max, g3Page],
      [g4Max, g4Page], [g5Max, g5Page],
    ];
    const sumMaxMem = vllmGroups.reduce((acc, [mp, sp]) => acc + mp * sp, 0);
    const nbprVllm = g0Page ? cdiv(sumMaxMem, g0Page) : 0;

    // --- 稳态持有口径（按 actual seqLen = input + output 与 spec_tokens/async_scheduling 计算） ---
    // kv_cache_manager.py:526-529: num_tokens_need_slot = (L - 1) + (1 + spec) + spec = L + 2*spec（Sync/Async 相同）
    const runtimeSpec = Math.max(0, Math.trunc(opts.runtimeSpecTokens || 0));
    const lookaheadSteady = 2 * runtimeSpec;
    const inFlightSteady = asyncOn ? (1 + runtimeSpec) : 0;
    function _v4SteadyGroup(Lv, win, blk) {
      if (!Lv) return 0;
      const alloc = cdiv(Lv + lookaheadSteady, blk);
      const freed = Math.floor(Math.max(0, Lv - inFlightSteady - win) / blk);
      return Math.max(0, alloc - freed);
    }
    const LSteady = Lt || La;
    const g0St = nR4 ? _mlaBlocks(LSteady + lookaheadSteady, 4) : 0;
    const g1St = nR128 ? _mlaBlocks(LSteady + lookaheadSteady, 128) : 0;
    const g2St = _v4SteadyGroup(LSteady, window, swaBlock);
    const g3St = g2St;
    const g4St = nR4 ? _v4SteadyGroup(LSteady, c4Window, c4Block) : 0;
    const g5St = nR128 ? _v4SteadyGroup(LSteady, c128Window, c128Block) : 0;
    const steadyPagesPerGroup = [g0St, g1St, g2St, g3St, g4St, g5St];
    const maxPagesPerGroup = [g0Max, g1Max, g2Max, g3Max, g4Max, g5Max];
    const transientPagesPerGroup = maxPagesPerGroup.map((mx, i) => Math.max(0, mx - steadyPagesPerGroup[i]));
    const steadyBlocksPerRequest = steadyPagesPerGroup.reduce((a, b) => a + b, 0);
    const transientBlocksPerPool = transientPagesPerGroup.reduce((a, b) => a + b, 0);
    const sumStride = Math.max(g0Page, g1Page, g2Page, g3Page, g4Page, g5Page);

    const effBpt = mlaBlock ? poolBpb / Math.max(1, mlaBlock) : 0.0;

    return {
      is_v4: true,
      block_size_resolved: mlaBlock,
      launch_block_size: blockSize,
      device_family: String(deviceFamily || "A2").toUpperCase(),
      // 页表实际取值(pad1=indexer/状态页,pad2=main/SWA/状态页);展示层据此解释
      page_t1_bytes: indexerPage,
      page_t2_bytes: mainMlaPage,
      kv_cache_dtype: String(deviceFamily || "").toUpperCase() === "A5"
        ? (String(kvCacheDtype || "auto").toLowerCase() === "bf16" ? "bf16" : "fp8")
        : "bf16",
      num_layers: ratios.length,
      ratio_counts: { r0: nR0, r4: nR4, r128: nR128 },
      num_blocks_per_request: numBlocksPerRequest,
      typical_num_blocks_per_request: typicalNumBlocksPerRequest,
      admission_length: LAdmission,
      typical_length: seqLen,
      pool_bytes_per_block: poolBpb,
      layer_tuple_page_bytes: layerTuplePageBytes,
      num_layer_tuples: numLayerTuples,
      sum_stride_bytes: sumStride,
      unify_pad_factor: 1.0,
      effective_bytes_per_token: effBpt,
      in_flight_tokens: inFlight,
      max_num_batched_tokens: mnbts,
      nbpr_vllm: nbprVllm,
      nbpr_vllm_source: "legacy_rc1_per_request",
      steady_blocks_per_request: steadyBlocksPerRequest,
      transient_blocks_per_pool: transientBlocksPerPool,
      steady_pages_per_group: steadyPagesPerGroup,
      steady_dims: {
        mla_block: mlaBlock, swa_block: swaBlock,
        c4_block: c4Block, c128_block: c128Block,
        window: window, c4_window: c4Window, c128_window: c128Window,
      },
      groups: {
        g0_mla_cr4: { max_pages: g0Max, sum_page: g0Page },
        g1_mla_cr128: { max_pages: g1Max, sum_page: g1Page },
        g2_swa_mtp: { max_pages: g2Max, sum_page: g2Page, window: window },
        g3_swa_sub: { max_pages: g3Max, sum_page: g3Page, window: window },
        g4_c4_state: { max_pages: g4Max, sum_page: g4Page, window: c4Window },
        g5_c128_state: { max_pages: g5Max, sum_page: g5Page, window: c128Window },
      },
      typical_groups: {
        mla: gMlaT, swa: gSwaT, c4_comp: gC4T, c128_comp: gC128T,
      },
    };
  }

  KVC.layoutV4 = {
    DSV4_BLOCK_SIZES, DSV4_BLOCK_SIZES_A5, DSV4_BLOCK_SIZES_A5_BF16,
    dsv4BlockSizes, v4QuantModuleSpec,
    approximateGcd, v4kvLayout,
  };
})(globalThis);
