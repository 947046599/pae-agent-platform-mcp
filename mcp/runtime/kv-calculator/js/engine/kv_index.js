/* kv_index.js — 单卡显存构成里的「KV + Index Cache」(visualizer 口径)。
 *
 * 口径:固定 tokens(131,072) × sequences(8),按 visualizer 的 KV / Index 精度
 * 逐 token 计字节;KV 按 TP 切分,Index Cache(MQA,单 K head)每个 rank 复制。
 *
 * 支持集合与 Eco-Sphere/infer-memory-visualizer 的 KV_MODEL_ID 对齐,并补上
 * 上游漏配的 GLM-5.3(与 GLM-5.2 同为 MLA + DSA indexer 结构)以及本工具自带的
 * DeepSeek-V4.1 系列(同为 DSV4 compress_ratios 结构)。不在集合里的模型不计算、
 * 也不展示 KV + Index Cache。
 *
 * 公式族(与 Eco-Sphere/kv-cache-calculator 的 calculator-core.js 同源):
 *   deepseek_v4_hybrid      compress_ratios + sliding_window + c4 indexer
 *   dsa_mla                 MLA latent + DSA indexer(GLM / DSV3.2 / Hy4)
 *   mla                     MLA latent(DSV3 / R1 / Kimi K2.x)
 *   qwen_linear_full_hybrid 只有 full_attention 层计 per-token KV
 *   mixed_full_sliding_gqa  full 层全量 + sliding 层按窗口截断
 *   minimax_msa             GQA 全层 KV + sparse 层 index side cache
 *   step5                   full 层对齐容量 + sliding 层窗口 + FP8 summary
 *   standard_gqa            普通 GQA
 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const GIB = 1024 * 1024 * 1024;

  // 支持集合 = visualizer 的 KV_MODEL_ID + GLM-5.3 + DeepSeek-V4.1 系列。
  const SUPPORTED = new Set([
    // DeepSeek V4(含本工具自带的 V4.1 变体)
    "DeepSeek-V4-Pro", "DeepSeek-V4-Pro-0813",
    "DeepSeek-V4-Flash", "DeepSeek-V4-Flash-0731",
    "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017",
    // DeepSeek V3.2(DSA/MLA)
    "DeepSeek-V3.2", "DeepSeek-V3.2-Exp", "DeepSeek-V3.2-Speciale",
    // DeepSeek V3 / R1(MLA)
    "DeepSeek-V3", "DeepSeek-V3-0324", "DeepSeek-R1-0528",
    // GLM(MLA + DSA indexer);GLM-5.3 是上游漏配项
    "GLM-5", "GLM-5.1", "GLM-5.2", "GLM-5.3",
    // Hunyuan Hy4 (MLA + DSA indexer)
    "Hy4-preview",
    // Kimi(MLA)
    "Kimi-K2.5", "Kimi-K2.6",
    // MiniMax(GQA / MSA)
    "MiniMax-M2.5", "MiniMax-M2.7", "MiniMax-M3",
    // Qwen3(GQA)
    "Qwen3-32B", "Qwen3-30B-A3B", "Qwen3-235B-A22B",
    // Qwen3.5 / 3.6(linear + full hybrid)
    "Qwen3.5-397B-A17B", "Qwen3.5-122B-A10B", "Qwen3.5-35B-A3B", "Qwen3.5-27B",
    "Qwen3.6-27B", "Qwen3.6-35B-A3B",
    // Step-5 本地适配(滑窗 + DSA summary)
    "Step-5-Preview",
  ]);

  function supports(name) {
    if (name && typeof name === "object") {
      return Boolean(compute(name, { tokens: 1, sequences: 1 }));
    }
    return Boolean(name && String(name).trim());
  }

  const num = KVC.util.numOrNull;
  const fmtN = (v) => Math.round(v).toLocaleString("en-US");

  function bytesRow(k, expr, bytes) { return { k: k, expr: expr, bytes: bytes }; }
  function textRow(k, expr, text) { return { k: k, expr: expr, text: text }; }

  function build(family, kvBytes, indexBytes, rows, note) {
    return {
      family: family,
      kvBytes: kvBytes,
      indexBytes: indexBytes,
      total: kvBytes + indexBytes,
      rows: rows,
      note: note || "",
    };
  }

  /** 按 layer_types 统计某种层数;layer_types 可能含 MTP/draft 的尾部条目,
   *  只取主干 num_hidden_layers 层。缺 layer_types 时用 config 里的显式层数。 */
  function countLayerType(cfg, want, fallback) {
    const lt = cfg.layer_types;
    const nL = Math.trunc(num(cfg.num_hidden_layers) || 0);
    if (Array.isArray(lt) && lt.length) {
      const list = nL ? lt.slice(0, nL) : lt;
      const n = list.filter((t) => String(t).toLowerCase() === want).length;
      if (n > 0) return n;
    }
    const v = num(fallback);
    return v !== null ? v : 0;
  }

  function hasLayerType(cfg, want) {
    const lt = cfg.layer_types;
    const nL = Math.trunc(num(cfg.num_hidden_layers) || 0);
    if (!Array.isArray(lt)) return false;
    const list = nL ? lt.slice(0, nL) : lt;
    return list.some((t) => String(t).toLowerCase() === want);
  }

  function headDimOf(cfg) {
    const hd = num(cfg.head_dim) || num(cfg.head_size);
    if (hd) return hd;
    const hidden = num(cfg.hidden_size), heads = num(cfg.num_attention_heads);
    return (hidden && heads) ? Math.floor(hidden / heads) : null;
  }

  /** DSA 的独立 index cache 层数:支持 indexer_types / index_topk_pattern / index_topk_freq / 缺省全 full。 */
  function indexerFullLayers(cfg, layers) {
    if (KVC.common && KVC.common.countDsaIndexerLayers) {
      const cnt = KVC.common.countDsaIndexerLayers(cfg, layers);
      return { count: cnt.full, source: cnt.source };
    }
    const types = cfg.indexer_types;
    if (Array.isArray(types) && types.length >= layers) {
      let n = 0;
      for (let i = 0; i < layers; i++) {
        if (String(types[i]).toLowerCase() === "full") n++;
      }
      return { count: n, source: "indexer_types" };
    }
    const explicit = num(cfg.indexer_full_layers);
    if (explicit !== null) return { count: Math.min(layers, explicit), source: "indexer_full_layers" };
    return { count: layers, source: "all_full" };
  }

  function compute(cfg, opts) {
    if (!cfg || typeof cfg !== "object") return null;
    cfg = KVC.util.innerConfig(cfg);
    if (!cfg || !Object.keys(cfg).length) return null;
    const o = opts || {};
    const tokens = Math.max(0, Math.trunc(o.tokens !== undefined ? o.tokens : 131072));
    const sequences = Math.max(0, Math.trunc(o.sequences !== undefined ? o.sequences : 8));
    const tp = Math.max(1, Math.trunc(o.tp || 1));
    const kvB = Number(o.kvBytesPerElem) > 0 ? Number(o.kvBytesPerElem) : 1;
    const idxB = Number(o.indexBytesPerElem) > 0 ? Number(o.indexBytesPerElem) : kvB;
    const name = String(o.modelName || "");

    const layers = Math.trunc(num(cfg.num_hidden_layers) || 0);
    if (!layers) return null;
    const hd = headDimOf(cfg);
    const kvh = Math.trunc((KVC.common && KVC.common.resolveKvHeads ? KVC.common.resolveKvHeads(cfg) : 0)
      || num(cfg.num_key_value_heads)
      || num(cfg.num_attention_groups) || 1);
    const localKvHeads = Math.max(1, Math.ceil(kvh / tp));
    const devFam = String(o.deviceFamily || "").toUpperCase();

    // ---- 1. DeepSeek-V4 / V4.1:compress_ratios + sliding_window + indexer ----
    // MLA 与 Indexer KV Cache 在 TP 间复制(vllm-ascend 不按 TP 切分)
    const ratiosAll = Array.isArray(cfg.compress_ratios) ? cfg.compress_ratios.map(Number) : null;
    if (ratiosAll && ratiosAll.length && hd) {
      const ratios = ratiosAll.slice(0, layers);   // 尾部 draft 行不参与层元组
      const window = Math.trunc(num(cfg.sliding_window) || 128);
      const ihd = Math.trunc(num(cfg.index_head_dim) || 128);
      const iheads = Math.trunc(num(cfg.index_num_key_heads) || 1);
      const kvSources = Array.isArray(cfg.kv_source_layer_ids) && cfg.kv_source_layer_ids.length
        ? new Set(cfg.kv_source_layer_ids.map((x) => Math.trunc(x)))
        : null;
      const isV41Cfg = String(cfg.model_type || "").toLowerCase() === "deepseek_v41" || Boolean(kvSources);
      let sliding = 0, compressed = 0;
      const ratioCounts = new Map();   // compress_ratio → 层数
      ratios.forEach((r, lid) => {
        sliding += window;
        if (r > 0 && (!kvSources || kvSources.has(lid))) {
          compressed += Math.floor(tokens / r);
          ratioCounts.set(r, (ratioCounts.get(r) || 0) + 1);
        }
      });
      const elems = sliding + compressed;
      // V4.1 源码口径 (deepseek_v41/cache_config.py:42-122 & model.py:732):
      //   仅 kv_source_layer_ids 的 indexer 拥有物理 k_cache (owns_k = role.is_kv_source)
      //   packed (A5/fp8): SWA=544 B/tok, MLA=320 B/state, index=68 B/state, folded(candidate)=68 B/tok
      //   bf16 (非 packed): SWA=1024 B/tok, MLA=1024 B/state, index=130 B/state, folded=0
      if (isV41Cfg) {
        const packed = kvB <= 1 && (!devFam || devFam === "A5");
        const swaPerTok = packed ? (hd + Math.floor(hd / 32) * 2) : (hd * 2);
        const mlaPerState = packed ? (Math.floor(hd / 2) + Math.floor(hd / 16) * 2) : (hd * 2);
        const idxPerState = packed ? (Math.floor(ihd / 2) + Math.floor(ihd / 32)) : (ihd * 1 + 2);
        const candId = num(cfg.candidate_source_layer_id);
        const hasFolded = packed && candId !== null && kvSources && kvSources.has(Math.trunc(candId));
        const foldedPerTok = hasFolded ? (Math.floor(ihd / 2) + Math.floor(ihd / 32)) : 0;
        const kvBytes = sequences * (sliding * swaPerTok + compressed * mlaPerState);
        const idxBytesMain = sequences * compressed * idxPerState;
        const idxBytesFolded = hasFolded ? sequences * tokens * foldedPerTok : 0;
        const indexBytes = idxBytesMain + idxBytesFolded;
        const ratioParts = Array.from(ratioCounts.entries()).sort((a, b) => b[0] - a[0])
          .map(([r, c]) => `ratio_${r}_kv_sources(${fmtN(c)}) × ⌊tokens(${fmtN(tokens)}) ÷ ${r}⌋`);
        const rows = [
          textRow("① sliding_window KV 元素（每序列）",
            `num_hidden_layers(${fmtN(ratios.length)}) × sliding_window(${fmtN(window)})`,
            fmtN(sliding)),
          textRow("② 压缩长上下文 KV 状态（每序列，仅 kv_source_layer_ids）",
            ratioParts.length ? ratioParts.join(" + ") : "0",
            fmtN(compressed)),
          bytesRow("③ KV Cache（SWA + 长上下文 MLA）",
            `sequences(${sequences}) × [SWA(${fmtN(sliding)}) × ${swaPerTok} B + MLA(${fmtN(compressed)}) × ${mlaPerState} B]`,
            kvBytes),
          bytesRow("④ Index Cache（仅 owns_k=kv_source 层" + (hasFolded ? " + folded candidate" : "") + "）",
            `sequences(${sequences}) × [index(${fmtN(compressed)}) × ${idxPerState} B`
            + (hasFolded ? ` + folded(${fmtN(tokens)}) × ${foldedPerTok} B` : "") + "]",
            indexBytes),
          bytesRow("⑤ 合计", `③ + ④`, kvBytes + indexBytes),
        ];
        return build("deepseek_v4_hybrid", kvBytes, indexBytes, rows,
          packed ? "DeepSeek-V4.1 A5 packed 口径：SWA 544B/tok、MLA 320B/state、Index 68B/state（仅 kv_source 持有物理 k_cache）。"
            : "DeepSeek-V4.1 BF16 非 packed 口径：SWA/MLA 1024B、Index 130B、无 folded cache。");
      }
      const kvBytes = sequences * elems * hd * kvB;
      // V4: indexer 挂在 ratio=4 (或 2) 的压缩层上，每层 index 元素数 = ⌊tokens ÷ ratio⌋。
      let idxLayers = 0, idxElems = 0;
      const idxCounts = new Map();     // indexer 层的 ratio → 层数
      ratios.forEach((r) => {
        const isIdxLayer = (r === 4 || r === 2);
        if (isIdxLayer && r > 0) {
          idxLayers++;
          idxElems += Math.floor(tokens / r);
          idxCounts.set(r, (idxCounts.get(r) || 0) + 1);
        }
      });
      const indexScaleB = idxB === 1 ? Math.max(1, Math.floor(ihd / 128)) * 4 : 0;
      const indexPerElemBytes = iheads * (ihd * idxB + indexScaleB);
      const indexBytes = sequences * idxElems * indexPerElemBytes;
      const ratioParts = Array.from(ratioCounts.entries()).sort((a, b) => b[0] - a[0])
        .map(([r, c]) => `ratio_${r}_layers(${fmtN(c)}) × ⌊tokens(${fmtN(tokens)}) ÷ compress_ratio(${r})⌋`);
      const idxParts = Array.from(idxCounts.entries()).sort((a, b) => b[0] - a[0])
        .map(([r, c]) => `ratio_${r}_indexer_layers(${fmtN(c)}) × ⌊tokens(${fmtN(tokens)}) ÷ compress_ratio(${r})⌋`);
      const rows = [
        textRow("① sliding_window KV 元素（每 token）",
          `num_hidden_layers(${fmtN(ratios.length)}) × sliding_window(${fmtN(window)})`,
          fmtN(sliding)),
        textRow("② 压缩 KV 元素（每 token）",
          ratioParts.length ? ratioParts.join(" + ") : "0",
          fmtN(compressed)),
        textRow("③ KV 元素合计（每 token）",
          `sliding(${fmtN(sliding)}) + compressed(${fmtN(compressed)})`,
          fmtN(elems)),
        bytesRow("④ KV Cache",
          `sequences(${sequences}) × KV元素(${fmtN(elems)}) × head_dim(${hd}) × kv_cache_bytes_per_element(${kvB} B)`,
          kvBytes),
      ];
      if (idxLayers > 0 && idxElems > 0) {
        rows.push(bytesRow("⑤ Index Cache",
          `sequences(${sequences}) × [${idxParts.join(" + ")}]`
          + ` × (${iheads} × ${ihd} × ${idxB} B${indexScaleB ? ` + ${indexScaleB} B scale` : ""})`,
          indexBytes));
        rows.push(bytesRow("⑥ 合计", `④ + ⑤`, kvBytes + indexBytes));
      }
      return build("deepseek_v4_hybrid", kvBytes, indexBytes, rows);
    }

    // ---- 2. Step-5 本地适配:full 层对齐容量 + sliding 层窗口 + FP8 summary ----
    const sparseCfg = (cfg.sparse_config && typeof cfg.sparse_config === "object")
      ? cfg.sparse_config : null;
    if (name === "Step-5-Preview" || (sparseCfg && sparseCfg.enabled && num(sparseCfg.proxy_dim))) {
      const full = countLayerType(cfg, "full_attention", 23) || 23;
      const slidingLayers = countLayerType(cfg, "sliding_attention", 69) || 69;
      const groups = Math.trunc(num(cfg.num_attention_groups_full_attention)
        || num(cfg.num_attention_groups) || num(cfg.num_key_value_heads) || 4);
      const shd = Math.trunc(num(cfg.head_dim_full_attention) || hd || 192);
      const win = Math.trunc(num(cfg.sliding_window) || 512);
      const idxDim = Math.trunc((sparseCfg && num(sparseCfg.proxy_dim)) || 256);
      const localHeads = Math.max(1, Math.ceil(groups / tp));
      const capacity = Math.ceil(tokens / 16) * 16;
      const retained = Math.min(tokens, win);
      const kvBytes = sequences * 2 * localHeads * shd * kvB
        * (full * capacity + slidingLayers * retained);
      const indexBytes = sequences * full * Math.floor(capacity / 8) * idxDim * idxB;
      const rows = [
        bytesRow("① KV Cache",
          `sequences(${sequences}) × kv_copies(2) × max(min_kv_heads_per_rank(1), ⌈kv_heads(${groups}) ÷ TP(${tp})⌉) × head_dim(${shd}) × kv_cache_bytes_per_element(${kvB} B)`
          + ` × [full_layers(${full}) × ⌈tokens(${fmtN(tokens)}) ÷ capacity_align_tokens(16)⌉ × capacity_align_tokens(16)`
          + ` + sliding_layers(${slidingLayers}) × min(tokens(${fmtN(tokens)}), sliding_window(${win}))]`,
          kvBytes),
        bytesRow("② Index Cache",
          `sequences(${sequences}) × full_layers(${full}) × ⌊aligned_capacity_tokens(${fmtN(capacity)}) ÷ summary_tokens_per_entry(8)⌋`
          + ` × summary_dim(${idxDim}) × index_cache_bytes_per_element(${idxB} B)`,
          indexBytes),
        bytesRow("③ 合计", `① + ②`, kvBytes + indexBytes),
      ];
      return build("step5", kvBytes, indexBytes, rows,
        "Step-5:full_attention 层保留完整 K/V,每 8 token 存一份 FP8 index summary;sliding 层按窗口截断。");
    }

    // ---- 3. Linear/Mamba/KDA + Full Hybrid（Qwen3.5/3.6/3.8 / Kimi-K3 / Ling / Ring）: 只有 full 层计 per-token KV ----
    const arch = (KVC.common && KVC.common.classifyArchitecture)
      ? KVC.common.classifyArchitecture(cfg) : null;
    const hasLinear = arch
      ? (arch.kv_family === "linear_hybrid")
      : (hasLayerType(cfg, "linear_attention") || hasLayerType(cfg, "linear"));
    if (hasLinear) {
      let full = 0;
      if (KVC.profile && KVC.profile.layerSplit) {
        full = Math.trunc(KVC.profile.layerSplit(cfg, layers)[0] || 0);
      } else {
        full = countLayerType(cfg, "full_attention", cfg.full_attention_layers);
        const lac = cfg.linear_attn_config;
        if (!full && lac && typeof lac === "object" && Array.isArray(lac.kda_layers) && lac.kda_layers.length) {
          full = Array.isArray(lac.full_attn_layers)
            ? lac.full_attn_layers.length : Math.max(0, layers - lac.kda_layers.length);
        }
        const mtLin = String(cfg.model_type || "").toLowerCase();
        if (!full && mtLin === "bailing_hybrid") {
          const gs = Math.max(2, Math.trunc(num(cfg.layer_group_size) || 5));
          full = layers - Math.floor(layers / gs) * (gs - 1);
        }
        if (!full) {
          const iv = Math.trunc(num(cfg.full_attention_interval)
            || ((mtLin === "qwen3_next" || mtLin.startsWith("qwen3_5")) ? 4 : 0));
          if (iv > 0) full = Math.ceil(layers / iv);
        }
      }
      if (!full) return null;
      const kvRankLin = num(cfg.kv_lora_rank);
      const ropeDimLin = num(cfg.qk_rope_head_dim);
      if (kvRankLin && ropeDimLin) {
        const mainPerTok = kvRankLin + ropeDimLin;
        const kvBytes = sequences * tokens * full * mainPerTok * kvB;
        const rows = [
          bytesRow("① KV Cache",
            `sequences(${sequences}) × tokens(${fmtN(tokens)}) × full_attention_layers(${full}) × (kv_lora_rank(${kvRankLin}) + qk_rope_head_dim(${ropeDimLin})) × kv_cache_bytes_per_element(${kvB} B)`,
            kvBytes),
        ];
        return build("linear_mla_hybrid", kvBytes, 0, rows,
          "linear(KDA/Mamba)层是固定大小的 per-request state，不随 token 线性增长；full 层为 MLA（TP 间复制）。");
      }
      if (!hd) return null;
      const kvBytes = sequences * tokens * full * 2 * localKvHeads * hd * kvB;
      const rows = [
        bytesRow("① KV Cache",
          `sequences(${sequences}) × tokens(${fmtN(tokens)}) × full_attention_layers(${full}) × kv_copies(2)`
          + ` × max(min_kv_heads_per_rank(1), kv_heads(${kvh}) ÷ TP(${tp}))(local_kv_heads(${localKvHeads})) × head_dim(${hd}) × kv_cache_bytes_per_element(${kvB} B)`,
          kvBytes),
      ];
      return build("qwen_linear_full_hybrid", kvBytes, 0, rows,
        "linear_attention(GDN/Mamba)层是固定大小的 per-request state,不随 token 线性增长,未计入 per-token KV。");
    }

    // ---- 4. full + sliding 混合 GQA:full 层全量,sliding 层按窗口截断 ----
    if (hasLayerType(cfg, "sliding_attention")) {
      const slidingLayers = countLayerType(cfg, "sliding_attention", cfg.sliding_attention_layers);
      const full = countLayerType(cfg, "full_attention", cfg.full_attention_layers);
      const win = Math.trunc(num(cfg.sliding_window) || 0);
      if (!slidingLayers || !win) return null;
      const retained = Math.min(tokens, win);
      const kvBytes = sequences * 2 * localKvHeads * hd * kvB
        * (tokens * full + retained * slidingLayers);
      const rows = [
        bytesRow("① KV Cache",
          `sequences(${sequences}) × kv_copies(2) × max(min_kv_heads_per_rank(1), kv_heads(${kvh}) ÷ TP(${tp}))(local_kv_heads(${localKvHeads})) × head_dim(${hd}) × kv_cache_bytes_per_element(${kvB} B)`
          + ` × [full_layers(${full}) × tokens(${fmtN(tokens)}) + sliding_layers(${slidingLayers}) × min(tokens(${fmtN(tokens)}), sliding_window(${win}))]`,
          kvBytes),
      ];
      return build("mixed_full_sliding_gqa", kvBytes, 0, rows);
    }

    // ---- 5. MiniMax MSA:全层 GQA KV + sparse 层的 index side cache ----
    const sac = (cfg.sparse_attention_config && typeof cfg.sparse_attention_config === "object")
      ? cfg.sparse_attention_config : null;
    if (sac && sac.use_sparse_attention) {
      const freq = Array.isArray(sac.sparse_attention_freq) ? sac.sparse_attention_freq : null;
      let sparseLayers = 0;
      if (freq) {
        const n = Math.min(layers, freq.length);
        for (let i = 0; i < n; i++) if (Number(freq[i]) === 1) sparseLayers++;
      } else {
        sparseLayers = Math.trunc(num(cfg.sparse_attention_layers) || layers);
      }
      const ihd = Math.trunc(num(sac.sparse_index_dim) || num(cfg.index_head_dim) || 128);
      const iheads = Math.trunc(num(cfg.index_num_key_heads) || 1);   // stored K heads
      const kvBytes = sequences * tokens * layers * 2 * localKvHeads * hd * kvB;
      const indexBytes = sequences * tokens * sparseLayers * iheads * ihd * idxB;
      const rows = [
        bytesRow("① KV Cache",
          `sequences(${sequences}) × tokens(${fmtN(tokens)}) × num_hidden_layers(${layers}) × kv_copies(2)`
          + ` × max(min_kv_heads_per_rank(1), kv_heads(${kvh}) ÷ TP(${tp}))(local_kv_heads(${localKvHeads})) × head_dim(${hd}) × kv_cache_bytes_per_element(${kvB} B)`,
          kvBytes),
        bytesRow("② Index Cache",
          `sequences(${sequences}) × tokens(${fmtN(tokens)}) × sparse_layers(${sparseLayers}) × index_k_heads(${iheads}) × index_head_dim(${ihd}) × index_cache_bytes_per_element(${idxB} B)`,
          indexBytes),
        bytesRow("③ 合计", `① + ②`, kvBytes + indexBytes),
      ];
      return build("minimax_msa", kvBytes, indexBytes, rows,
        "MSA 的 indexer 是单 K head 的 block 选择缓存,每个 rank 复制。");
    }

    // ---- 6. MLA / DSA-MLA:latent KV(+ full indexer 层的 index cache) ----
    const kvRank = num(cfg.kv_lora_rank);
    const ropeDim = num(cfg.qk_rope_head_dim);
    if (kvRank && ropeDim) {
      // vllm-ascend 中 MLA latent 与 Indexer KV Cache 在 TP 间全量复制，不按 TP 切分
      const mainPerTok = kvRank + ropeDim;
      const kvBytes = sequences * tokens * layers * mainPerTok * kvB;
      const rows = [
        textRow("① KV 每层每 token",
          `(kv_lora_rank(${kvRank}) + qk_rope_head_dim(${ropeDim})) × kv_cache_bytes_per_element(${kvB} B)`,
          `${fmtN(mainPerTok * kvB)} B`),
        bytesRow("② KV Cache",
          `sequences(${sequences}) × tokens(${fmtN(tokens)}) × num_hidden_layers(${layers}) × main_per_token_bytes(${fmtN(mainPerTok * kvB)} B)`,
          kvBytes),
      ];
      let indexBytes = 0;
      const ihd = num(cfg.index_head_dim);
      if (ihd) {
        const plan = indexerFullLayers(cfg, layers);
        const iheads = Math.trunc(num(cfg.index_num_key_heads) || 1);
        const idxScaleB = idxB === 1 ? Math.max(1, Math.floor(ihd / 128)) * 4 : 0;
        const idxPerTok = iheads * (ihd * idxB + idxScaleB);
        indexBytes = sequences * tokens * plan.count * idxPerTok;
        const shared = layers - plan.count;
        rows.push(textRow("③ Index 每层每 token",
          `index_num_key_heads(${iheads}) × (index_head_dim(${ihd}) × index_cache_bytes_per_element(${idxB} B)${idxScaleB ? ` + ${idxScaleB} B scale` : ""})`,
          `${fmtN(idxPerTok)} B`));
        rows.push(bytesRow("④ Index Cache",
          `sequences(${sequences}) × tokens(${fmtN(tokens)}) × full_indexer_layers(${plan.count}${plan.source === "all_full" ? ", 配置无 indexer_types → 全 full" : ""})`
          + ` × index_per_token_bytes(${fmtN(idxPerTok)} B)（shared ${shared} 层复用 full 层，不单独分配）`,
          indexBytes));
        rows.push(bytesRow("⑤ 合计", `② + ④`, kvBytes + indexBytes));
        return build("dsa_mla", kvBytes, indexBytes, rows,
          "MLA latent 每层只存 (kv_lora_rank + qk_rope_head_dim) 且 TP 间复制;DSA indexer 只在 full 层分配独立 index cache。");
      }
      return build("mla", kvBytes, 0, rows);
    }

    // ---- 7. 普通 GQA ----
    if (!hd) return null;
    const kvBytes = sequences * tokens * layers * 2 * localKvHeads * hd * kvB;
    const rows = [
      bytesRow("① KV Cache",
        `sequences(${sequences}) × tokens(${fmtN(tokens)}) × num_hidden_layers(${layers}) × kv_copies(2)`
        + ` × max(min_kv_heads_per_rank(1), kv_heads(${kvh}) ÷ TP(${tp}))(local_kv_heads(${localKvHeads})) × head_dim(${hd}) × kv_cache_bytes_per_element(${kvB} B)`,
        kvBytes),
    ];
    return build("standard_gqa", kvBytes, 0, rows);
  }

  KVC.kvIndex = { SUPPORTED, supports, compute, GIB };
})(globalThis);
