/* common.js — 移植自 kv-cache-analyse/scripts/kvcap/common.py
   单常数 per-token KV 公式(含 MLA override 表)、GIB、DEVICE_HBM_GB。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { dget, numOrNull: num } = KVC.util;

  // vLLM reports HBM in GiB (2^30). HBM↔bytes 用 2^30(非 1e9),num_blocks 才与
  // vLLM "Available KV cache memory" / "# GPU blocks" 对齐。
  const GIB = Math.pow(2, 30);

  // Per-device HBM (GiB),budget 按 die/rank 口径。A2-280T=64G/卡(单 die);
  // A3-560T=128G/卡÷2 die=64G/die;A5 单 die:950PR=128G / 950DT=96G。
  // 键直接用下拉框的显示名(A2/A3/950PR/950DT),不再用 a2/a5-dt 这类别名
  const DEVICE_HBM_GB = { A2: 64, A3: 64, "950PR": 128, "950DT": 96 };

  // chat 模板的固定 token 开销，按模板族（= model_config.model_type）分组。
  // 只有实测过的族才给数值；未登记的族返回 null（未知），由调用方降级为 0 并在 UI 提示。
  //   none             —— 裸 prompt（/v1/completions），不加 token，所有族恒 0
  //   chat-thinking    —— /v1/chat/completions 默认（thinking 开）
  //   chat-no-thinking —— chat 模板 + enable_thinking=false
  //
  // DeepSeek-V4（2026-10-30 实测渲染空内容，与用户内容无关）：
  //   thinking 开 = 1 BOS + 79 提示词 + 3 特殊 token = 83；关 = BOS + 两个角色标记 + </think> = 4
  // DeepSeek-V4.1-Flash-1017（2026-11-12 bench 反算）：
  //   total input ÷ 640 = 16,414，减 random 16,384 ⇒ thinking 开 = 30。
  //   关 thinking 的分支未校准（模板与 V4 不同，不能搬运 V4 的 4），置 null。
  const CHAT_TEMPLATE_TOKENS = {
    deepseek_v4: { none: 0, "chat-thinking": 83, "chat-no-thinking": 4 },
    deepseek_v41: { none: 0, "chat-thinking": 30, "chat-no-thinking": null },
  };

  /** 模板模式 + 模型族 → 固定 token 增量。
   *  none 恒 0；族或模式未登记时返回 null（表示"未校准"，调用方按 0 计并提示）。 */
  function chatTemplateTokens(mode, modelType) {
    const key = String(mode || "none");
    if (key === "none") return 0;
    const fam = String(modelType || "").toLowerCase();
    const row = Object.prototype.hasOwnProperty.call(CHAT_TEMPLATE_TOKENS, fam)
      ? CHAT_TEMPLATE_TOKENS[fam] : null;
    if (!row || !Object.prototype.hasOwnProperty.call(row, key)) return null;
    return row[key];
  }

  function loadMemoryDefaults() {
    return KVC.DATA.memoryDefaults;
  }

  /** 对应 common.py normalize_model_key:strip/lower/_→-/去掉一层 org/ 前缀。
   *  与 profile.js 的 normalizeModelKeyProfile 语义不同,严禁合并。 */
  function normalizeModelKey(name) {
    let s = (name || "").trim().toLowerCase().replace(/_/g, "-");
    s = s.replace(/^[^/]+\//, "");
    return s;
  }

  /** KV 缓存精度的字节数:auto 按设备(dtypeB)解析;显式 fp8=1、bf16=2。
   *  vLLM 的 --kv-cache-dtype 对所有模型统一生效(fp8 时 KV 元素减半),
   *  因此这里不能只在 V4 分支用。 */
  function kvDtypeBytes(kvCacheDtype, defaultBytes) {
    const t = String(kvCacheDtype || "auto").toLowerCase();
    if (t === "fp8" || t === "fp8_e4m3" || t === "fp8_e5m2") return 1;
    if (t === "bf16" || t === "bfloat16" || t === "fp16" || t === "float16") return 2;
    return defaultBytes;
  }

  /** 判定是否为 DSA-MLA（含 GLM-5 / DS-V3.2 / Hy4-preview 等）模型。 */
  function isDsaMlaProfile(profile) {
    if (!profile || typeof profile !== "object") return false;
    const idxDim = num(dget(profile, "index_head_dim", null));
    const idxTopk = dget(profile, "index_topk", null);
    if (idxTopk !== null && idxTopk !== undefined && Number(idxTopk) > 0) return true;
    const mt = String(dget(profile, "model_type", null) || "").toLowerCase();
    if ((mt === "glm_moe_dsa" || mt === "deepseek_v32" || mt === "hy_v4") && idxDim > 0) return true;
    const lt = dget(profile, "layer_types", null);
    if (idxDim > 0 && Array.isArray(lt) && lt.some((t) => String(t).toLowerCase().includes("sparse_attention"))) {
      return true;
    }
    return false;
  }

  /** 统计 DSA 独立 full indexer 层数，优先顺序与 vllm/model_executor/models/deepseek_v2.py:1141-1152 一致：
   *  1. indexer_types (full / shared)
   *  2. index_topk_pattern ("F" vs "S")
   *  3. index_topk_freq > 1 + index_skip_topk_offset (默认 2)
   *  4. indexer_full_layers 显式数
   *  5. 缺省全 full（保守兜底） */
  function countDsaIndexerLayers(profile, numLayers) {
    const nL = Math.max(0, Math.trunc(numLayers || 0));
    if (!nL) return { full: 0, shared: 0, source: "none" };
    const types = dget(profile, "indexer_types", null);
    if (Array.isArray(types) && types.length >= nL) {
      let full = 0;
      for (let i = 0; i < nL; i++) {
        if (String(types[i]).toLowerCase() === "full") full++;
      }
      return { full: full, shared: nL - full, source: "indexer_types" };
    }
    const pattern = dget(profile, "index_topk_pattern", null);
    if ((typeof pattern === "string" || Array.isArray(pattern)) && pattern.length >= nL) {
      let full = 0;
      for (let i = 0; i < nL; i++) {
        if (String(pattern[i]).toUpperCase() !== "S") full++;
      }
      return { full: full, shared: nL - full, source: "index_topk_pattern" };
    }
    const freq = Math.trunc(num(dget(profile, "index_topk_freq", null)) || 0);
    if (freq > 1) {
      const offsetRaw = num(dget(profile, "index_skip_topk_offset", null));
      const offset = offsetRaw !== null ? Math.trunc(offsetRaw) : 2;
      let full = 0;
      for (let i = 0; i < nL; i++) {
        const skip = (Math.max(i - offset + 1, 0) % freq) !== 0;
        if (!skip) full++;
      }
      return { full: full, shared: nL - full, source: "index_topk_freq" };
    }
    const explicit = num(dget(profile, "indexer_full_layers", null));
    if (explicit !== null) {
      const full = Math.max(0, Math.min(nL, Math.trunc(explicit)));
      return { full: full, shared: nL - full, source: "indexer_full_layers" };
    }
    return { full: nL, shared: 0, source: "all_full_default" };
  }

  /** 单常数 per-token KV(字节),返回 { bpt, source }。
   *  per-token KV = 2(K,V) × (full_attention 层数 + MTP 层数[仅 runtime spec>0])
   *  × kv_heads × head_dim × dtype。linear/mamba 层持有固定 per-request state,
   *  另走 block overhead 口径。
   *  kvCacheDtype: --kv-cache-dtype 的解析结果,对所有模型生效。 */
  function kvBytesPerToken(profile, model, defaults, runtimeSpecTokens, kvCacheDtype) {
    if (runtimeSpecTokens === undefined) runtimeSpecTokens = 0;
    // MLA / DSA-MLA 结构推导(替代原 mla_kv_bytes_per_token_overrides 硬编码表):
    //   per-token = num_layers × (kv_lora_rank + qk_rope_head_dim) × kv_dtype_bytes
    //             + (DSA 时) indexer_layers × index_k_bytes_per_token
    // indexer 覆盖 index_topk / glm_moe_dsa / deepseek_v32 / hy_v4 等稀疏 MLA 模型。
    const baseDtypeB = parseFloat(dget(defaults, "kv_dtype_bytes_default", 2));
    const dtypeB = kvDtypeBytes(kvCacheDtype, baseDtypeB);
    {
      const kvLora = num(dget(profile, "kv_lora_rank", null));
      const ropeDim = num(dget(profile, "qk_rope_head_dim", null));
      if (kvLora && ropeDim) {
        const nL = Math.trunc(dget(profile, "num_kv_layers", null) || 0)
          || Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
        const mtp = runtimeSpecTokens > 0
          ? Math.trunc(dget(profile, "mtp_num_layers", null) || 0) : 0;
        const layers = nL + mtp;
        if (layers > 0) {
          const main = layers * (kvLora + ropeDim) * dtypeB;
          // DSA indexer:index_head_dim × index_num_key_heads × dtype,只在 full indexer 层 (+ MTP 层)
          const idxDim = num(dget(profile, "index_head_dim", null));
          const idxHeads = Math.trunc(num(dget(profile, "index_num_key_heads", null)) || 1);
          const hasDsa = isDsaMlaProfile(profile);
          let idx = 0, idxLayers = 0;
          if (hasDsa && idxDim) {
            const cnt = countDsaIndexerLayers(profile, nL);
            // deepseek_v2.py:1164: MTP 层总是构造独立 Indexer
            idxLayers = cnt.full + mtp;
            // DeepseekV32IndexerCache: fp8(1B) pairs with 4B fp32 scale per 128-dim block
            const scaleB = dtypeB === 1 ? Math.max(1, Math.floor(idxDim / 128)) * 4 : 0;
            idx = idxLayers * idxHeads * (idxDim * dtypeB + scaleB);
          }
          return {
            bpt: main + idx,
            source: "mla_structural(kv_lora_rank+rope)×layers"
              + (idx ? `+dsa_indexer(×${idxLayers})` : ""),
          };
        }
      }
    }

    const baseLayers = dget(profile, "num_kv_layers", null) || dget(profile, "num_hidden_layers", null);
    // MTP 仅在运行时启用(spec_tokens>0)才计入 per-token KV。
    const mtpLayers = runtimeSpecTokens > 0 ? Math.trunc(dget(profile, "mtp_num_layers", null) || 0) : 0;
    const effLayers = (baseLayers ? Math.trunc(baseLayers) : 0) + mtpLayers;
    const kvHeads = dget(profile, "num_key_value_heads", null);
    const headDim = dget(profile, "head_dim", null);
    if (effLayers && kvHeads && headDim) {
      let bpt = 2 * Math.trunc(effLayers) * Math.trunc(kvHeads) * Math.trunc(headDim) * dtypeB;
      // hybrid(linear/mamba)的 page 对齐因子 TP 相关,由 evaluate_combo 内
      // resolve_hybrid_block_size 逐组合推导;此处返回 RAW 值。
      const factor = parseFloat(dget(defaults, "kv_page_alignment_factor", null) || 1.0);
      bpt *= factor;
      let src;
      if (dget(profile, "has_linear_attention", null)) {
        src = mtpLayers ? "mha_formula_full_attn+mtp(raw,page_align_per_combo)" : "mha_formula(raw,page_align_per_combo)";
      } else {
        src = mtpLayers ? "mha_formula_full_attn+mtp" : "mha_formula";
      }
      if (dtypeB !== baseDtypeB) src += `×kv_cache_dtype(${dtypeB}B)`;
      return { bpt: parseFloat(bpt), source: src };
    }

    // 缺 dims 的保守回退 ~128KiB/token
    return { bpt: 131072.0, source: "fallback_default_128KiB" };
  }

  /** 解析每层 K/V 头数（兼容 GQA、Step-3.5 num_key_value_heads 缺省、Step-5 num_attention_groups）。 */
  function resolveKvHeads(inner) {
    if (!inner || typeof inner !== "object") return 0;
    const explicit = dget(inner, "num_key_value_heads", null)
      || dget(inner, "num_attention_groups", null)
      || dget(inner, "num_attention_groups_full_attention", null);
    if (explicit) return Math.trunc(explicit);
    const mt = String(dget(inner, "model_type", null) || "").toLowerCase();
    if (mt === "step3p5") return 8;
    if (mt === "step5") return 4;
    return Math.trunc(dget(inner, "num_attention_heads", null) || 0);
  }

  /** 判断是否为多模态（VL）配置（兼容原始 config / inner / profile）。 */
  function isVlConfig(rawCfg) {
    if (!rawCfg || typeof rawCfg !== "object") return false;
    const inner = KVC.util.innerConfig(rawCfg);
    if (dget(rawCfg, "vision_config", null) || dget(inner, "vision_config", null)) return true;
    if (dget(rawCfg, "image_token_id", null) !== null && dget(rawCfg, "image_token_id", null) !== undefined) return true;
    if (dget(inner, "image_token_id", null) !== null && dget(inner, "image_token_id", null) !== undefined) return true;
    const wb = dget(inner, "weight_breakdown", null);
    if (wb && Number(wb.vision_params_b) > 0) return true;
    const mt = String(dget(inner, "model_type", null) || "").toLowerCase();
    if (/_vl\b|kimi_k25/i.test(mt)) return true;
    const archs = dget(rawCfg, "architectures", null) || dget(inner, "architectures", null);
    if (Array.isArray(archs) && archs.some((a) => /VL|ConditionalGeneration/i.test(String(a)))) return true;
    return false;
  }

  const _LINEAR_LT = new Set(["linear_attention", "linear", "mamba", "recurrent", "rwkv"]);

  /** 正交架构分类（单一事实源）：
   *    1) kv_family  — 5 大 KV 块池与并发调度族：
   *         v41_cross_layer   DeepSeek-V4.1 跨层共享压缩 + 环形状态 + SWA
   *         v4_compressed     DeepSeek-V4 compress_ratios 多压缩率分层
   *         swa_hybrid        SWA + Full Attention 混合组（Step-3.5 / Step-3.7 / Step-5）
   *         linear_hybrid     Linear / Mamba / KDA + Full Attention 混合（Qwen3.5/3.6/3.8 / Kimi-K3 / Ling / Ring）
   *         single_group_full 单组全量（Standard GQA / Pure MLA / DSA-MLA / MSA-GQA）
   *    2) kv_traits  — 注意力机制（mla / gqa）与可插拔 Indexer 特征
   *    3) mem_traits — 正交显存与分片特征（moe/dense、vl/text、attn_sharding） */
  function classifyArchitecture(profileOrConfig) {
    const raw = (profileOrConfig && typeof profileOrConfig === "object") ? profileOrConfig : {};
    const cfg = KVC.util.innerConfig(raw);
    const mt = String(dget(cfg, "model_type", null) || "").toLowerCase();
    const ratios = dget(cfg, "compress_ratios", null);
    const kvSources = dget(cfg, "kv_source_layer_ids", null);
    const lt = dget(cfg, "layer_types", null);
    const swWin = Math.trunc(num(dget(cfg, "sliding_window", null)) || 0);
    const hasSwLt = Array.isArray(lt) && lt.some((t) => String(t).toLowerCase() === "sliding_attention");
    const hasFullLt = Array.isArray(lt) && lt.some((t) => String(t).toLowerCase() === "full_attention");
    const hasSwCounts = (num(dget(cfg, "sliding_attention_layers", null)) || 0) > 0
      && (num(dget(cfg, "full_attention_layers", null)) || 0) > 0;
    const isSwaHybrid = swWin > 0 && (hasSwCounts || (hasSwLt && hasFullLt)
      || mt === "step3p5" || mt === "step3p7" || mt === "step5");

    const hasLinFlag = Boolean(dget(cfg, "has_linear_attention", null)
      || (num(dget(cfg, "num_linear_attn_layers", null)) || 0) > 0);
    const hasLinLt = Array.isArray(lt) && lt.some((t) => _LINEAR_LT.has(String(t).toLowerCase()));
    const lac = dget(cfg, "linear_attn_config", null);
    const hasLac = Boolean(lac && typeof lac === "object"
      && Array.isArray(lac.kda_layers) && lac.kda_layers.length > 0);
    const isLinMt = mt === "bailing_hybrid" || mt === "kimi_linear" || mt === "qwen3_next"
      || mt.startsWith("qwen3_5") || mt.startsWith("qwen3_6") || mt.startsWith("qwen3_8");
    const isLinearHybrid = hasLinFlag || hasLinLt || hasLac || isLinMt;

    let kvFamily = "single_group_full";
    if (mt === "deepseek_v41" || (Array.isArray(kvSources) && kvSources.length > 0)) {
      kvFamily = "v41_cross_layer";
    } else if (Array.isArray(ratios) && ratios.length > 0) {
      kvFamily = "v4_compressed";
    } else if (isSwaHybrid) {
      kvFamily = "swa_hybrid";
    } else if (isLinearHybrid) {
      kvFamily = "linear_hybrid";
    }

    const isMla = Boolean(
      (num(dget(cfg, "kv_lora_rank", null)) && num(dget(cfg, "qk_rope_head_dim", null)))
      || dget(cfg, "attention_type", null) === "mla"
      || (Array.isArray(ratios) && ratios.length > 0)
    );
    const sac = dget(cfg, "sparse_attention_config", null);
    const sparseCfg = dget(cfg, "sparse_config", null);
    const hasMsa = Boolean((num(dget(cfg, "msa_sparse_layers", null)) || 0) > 0
      || (sac && typeof sac === "object" && sac.use_sparse_attention));
    const hasStep5Summary = Boolean((num(dget(cfg, "step5_summary_proxy_dim", null)) || 0) > 0
      || (sparseCfg && typeof sparseCfg === "object" && sparseCfg.enabled && num(sparseCfg.proxy_dim))
      || mt === "step5");

    let indexer = "none";
    if (kvFamily === "v41_cross_layer") indexer = "v41_shared";
    else if (kvFamily === "v4_compressed") indexer = "v4_ratio";
    else if (isMla && isDsaMlaProfile(cfg)) indexer = "dsa_mla";
    else if (hasMsa) indexer = "msa_gqa";
    else if (hasStep5Summary) indexer = "step5_summary";

    let attnSharding = isMla ? "mla" : "gqa";
    if (kvFamily === "v41_cross_layer" || kvFamily === "v4_compressed") attnSharding = "v4_mla";
    else if (indexer === "dsa_mla") attnSharding = "dsa_mla";
    else if (indexer === "msa_gqa") attnSharding = "msa_gqa";

    return {
      kv_family: kvFamily,
      kv_traits: {
        attn_type: isMla ? "mla" : "gqa",
        indexer: indexer,
      },
      mem_traits: {
        ffn_type: KVC.util.isMoeConfig(cfg) ? "moe" : "dense",
        modality: isVlConfig(raw) ? "vl" : "text",
        attn_sharding: attnSharding,
      },
    };
  }

  KVC.common = { GIB, DEVICE_HBM_GB, loadMemoryDefaults, normalizeModelKey, kvBytesPerToken,
    kvDtypeBytes, isDsaMlaProfile, countDsaIndexerLayers, resolveKvHeads, isVlConfig,
    classifyArchitecture, CHAT_TEMPLATE_TOKENS, chatTemplateTokens };
})(globalThis);
