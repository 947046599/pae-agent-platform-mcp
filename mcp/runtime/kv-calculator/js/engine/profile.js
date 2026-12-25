/* profile.js — 移植自 kv-cache-analyse/scripts/model_profile.py
   HF config → ModelProfile(profile dict)构建 + refine_weight_gb 组件计价。
   输出对象保持 Python dataclass 的 snake_case 字段与 null 语义。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { roundN, dget, unwrapConfig, innerConfig, isMoeConfig } = KVC.util;
  const GIB = Math.pow(2, 30);

  const QUANT_BYTES = {
    bf16: 2.0, bfloat16: 2.0, fp16: 2.0,
    w8a8: 1.0, "w8a8c16": 1.0, "w8a8c8": 1.0,
    fp8: 1.0, fp8e4m3: 1.0,
    "w4a8": 0.5, "w4a8c16": 0.5, "w4a8c8": 0.5,
    // FP4 元素 4bit（E2M1）→ 0.5 B/param；MXFP4 每 32 元素 1B E8M0 scale →
    // 专家部分实际 ≈ 0.531 B，这里按元素字节取 0.5（与 fp8/w8a8 同口径，忽略 scale）。
    fp4: 0.5, mxfp4: 0.5, nvfp4: 0.5,
    // 官方 DSV4 混合权重：专家 MXFP4 + 其余 MXFP8。按 DSV4 的参数分布
    // （routed experts ≈ 97.5%）加权：0.975×0.5 + 0.025×1 = 0.5125 B/param。
    fp4fp8: 0.5125,
  };

  function normalizeQuantKey(q) {
    const key = (q || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    const aliases = {
      bf16: "bf16", bfloat16: "bf16", fp16: "bf16",
      w8a8: "w8a8", w8a8c16: "w8a8", w8a8c8: "w8a8",
      w4a8: "w4a8", w4a8c16: "w4a8", w4a8c8: "w4a8",
      fp4: "fp4", fp4e2m1: "fp4", mxfp4: "fp4", nvfp4: "fp4",
      fp4fp8: "fp4fp8", mixedfp4fp8: "fp4fp8",
    };
    return aliases[key] !== undefined ? aliases[key] : key;
  }

  function quantBytes(q) {
    const key = normalizeQuantKey(q);
    const has = (k) => Object.prototype.hasOwnProperty.call(QUANT_BYTES, k);
    if (!has(key) && key !== "bf16" && key !== "w8a8" && key !== "w4a8") {
      for (const k of Object.keys(QUANT_BYTES)) {
        if (key.startsWith(k.replace(/\./g, ""))) return QUANT_BYTES[k];
      }
    }
    if (has(key)) return QUANT_BYTES[key];
    const nq = normalizeQuantKey(q);
    return has(nq) ? QUANT_BYTES[nq] : 1.0;
  }

  function loadParamsTable() {
    return dget(KVC.DATA, "paramsTable", null) || {};
  }

  /** 对应 model_profile.py normalize_model_key(zhipuai/deepseek-ai/qwen 前缀版)。
   *  与 common.js 的 normalizeModelKey 语义不同,严禁合并。 */
  function normalizeModelKeyProfile(name) {
    let s = (name || "").trim().toLowerCase();
    s = s.replace(/_/g, "-").replace(/ /g, "-");
    s = s.replace(/^zhipuai\//, "");
    s = s.replace(/^deepseek-ai\//, "");
    s = s.replace(/^qwen\//, "");
    return s;
  }

  function paramsFromName(name) {
    const table = loadParamsTable();
    const key = normalizeModelKeyProfile(name);
    if (Object.prototype.hasOwnProperty.call(table, key)) return table[key];
    for (const alias of Object.keys(table)) {
      if (key.startsWith(alias) || key.includes(alias)) return table[alias];
    }
    const m = key.match(/(\d+(?:\.\d+)?)\s*b\b/);
    if (m) return parseFloat(m[1]);
    return null;
  }

  function estimateParamsFromHfConfig(cfg) {
    let inner = cfg;
    for (const nest of ["text_config", "llm_config", "language_config"]) {
      if (typeof (cfg || {})[nest] === "object" && cfg[nest] !== null) { inner = cfg[nest]; break; }
    }
    const hidden = Math.trunc(dget(inner, "hidden_size", null) || 0);
    const layers = Math.trunc(dget(inner, "num_hidden_layers", null) || 0);
    const intermediate = Math.trunc(dget(inner, "intermediate_size", null) || hidden * 4);
    const vocab = Math.trunc(dget(inner, "vocab_size", null) || 0);
    if (!(hidden && layers)) return null;
    let dense = layers * (4 * hidden * hidden + 3 * hidden * intermediate) + vocab * hidden;
    const n_experts = Math.trunc(
      dget(inner, "num_local_experts", null) || dget(inner, "n_routed_experts", null)
      || dget(inner, "num_experts", null) || dget(inner, "moe_num_experts", null) || 0);
    if (n_experts > 0) {
      const moe_inter = Math.trunc(
        dget(inner, "moe_intermediate_size", null) || dget(inner, "ffn_hidden_size", null)
        || Math.trunc(intermediate / 4) || 1);
      dense = layers * (4 * hidden * hidden) + vocab * hidden;
      dense += layers * n_experts * (3 * hidden * moe_inter);
    }
    return dense / 1e9;
  }

  function unwrapModelConfig(data) {
    return unwrapConfig(data);
  }

  const NON_KV_LAYER_TYPES = new Set(["linear_attention", "linear", "mamba", "recurrent", "rwkv"]);

  function _bailingLinearCount(inner, totalLayers) {
    const gs = Math.max(2, Math.trunc(dget(inner, "layer_group_size", null) || 5));
    return Math.floor(totalLayers / gs) * (gs - 1);
  }

  function _resolveKvHeads(inner) {
    if (KVC.common && KVC.common.resolveKvHeads) return KVC.common.resolveKvHeads(inner);
    const explicit = dget(inner, "num_key_value_heads", null)
      || dget(inner, "num_attention_groups", null)
      || dget(inner, "num_attention_groups_full_attention", null);
    if (explicit) return Math.trunc(explicit);
    const mt = String(dget(inner, "model_type", null) || "").toLowerCase();
    if (mt === "step3p5") return 8;
    if (mt === "step5") return 4;
    return Math.trunc(dget(inner, "num_attention_heads", null) || 0);
  }

  function layerSplit(inner, totalLayers) {
    if (!totalLayers) return [null, 0, "all_layers"];
    const layerTypes = dget(inner, "layer_types", null);
    if (Array.isArray(layerTypes) && layerTypes.length > 0) {
      // 部分模型(如 Step-3.5 / Step-5)把 MTP 层类型追加在 layer_types 尾部,须只统计主干层
      const mainTypes = layerTypes.length > totalLayers ? layerTypes.slice(0, totalLayers) : layerTypes;
      let nonKv = 0;
      for (const t of mainTypes) if (NON_KV_LAYER_TYPES.has(String(t).toLowerCase())) nonKv++;
      const numKv = mainTypes.length - nonKv;
      if (numKv <= 0) return [mainTypes.length, 0, "layer_types_all_nonkv_fallback"];
      return [numKv, nonKv, "layer_types"];
    }
    // Kimi-K3 (kimi_linear): layer split lives in linear_attn_config.{full_attn_layers, kda_layers}
    const lac = dget(inner, "linear_attn_config", null);
    if (lac && typeof lac === "object" && Array.isArray(lac.kda_layers) && lac.kda_layers.length > 0) {
      const kdaTotal = lac.kda_layers.length;
      const fullTotal = Array.isArray(lac.full_attn_layers)
        ? lac.full_attn_layers.length : Math.max(0, totalLayers - kdaTotal);
      if (kdaTotal > 0 && fullTotal > 0 && kdaTotal + fullTotal === totalLayers) {
        return [fullTotal, kdaTotal, "linear_attn_config"];
      }
    }
    const mt = String(dget(inner, "model_type", null) || "").toLowerCase();
    // Ling-2.5/2.6/3.0 & Ring-2.5 (bailing_hybrid): every layer_group_size(default 5) has (gs-1) KDA + 1 MLA; tail is MLA
    if (mt === "bailing_hybrid") {
      const nonKv = _bailingLinearCount(inner, totalLayers);
      if (nonKv > 0 && nonKv < totalLayers) {
        return [totalLayers - nonKv, nonKv, "bailing_hybrid"];
      }
    }
    const interval = dget(inner, "full_attention_interval", null);
    let iv = 0;
    if (interval) { iv = Math.trunc(interval); }
    else {
      if (mt === "qwen3_next" || mt.startsWith("qwen3_5")) iv = 4;
    }
    if (iv > 0) {
      const numKv = Math.ceil(totalLayers / iv);
      return [numKv, Math.max(0, totalLayers - numKv), "full_attention_interval"];
    }
    return [totalLayers, 0, "all_layers"];
  }

  function countAttentionSubtypes(inner, totalLayers, mtpLayers, nonKv) {
    const layerTypes = dget(inner, "layer_types", null);
    if (!totalLayers || !Array.isArray(layerTypes) || layerTypes.length === 0) return null;
    const mainTypes = layerTypes.slice(0, totalLayers);
    let sliding = 0;
    for (const t of mainTypes) if (String(t).toLowerCase() === "sliding_attention") sliding++;
    if (sliding <= 0) return null;
    const full = Math.max(0, mainTypes.length - (nonKv || 0) - sliding);
    let mtpSliding = 0;
    if (mtpLayers > 0) {
      for (const t of layerTypes.slice(totalLayers, totalLayers + mtpLayers)) {
        if (String(t).toLowerCase() === "sliding_attention") mtpSliding++;
      }
    }
    return { sliding_attention_layers: sliding, full_attention_layers: full, mtp_sliding_layers: mtpSliding };
  }

  function countKvLayers(inner, totalLayers) {
    const [numKv, _linear, source] = layerSplit(inner, totalLayers);
    return [numKv, source];
  }

  function computeHybridLayout(fullCount, linearCount) {
    if (linearCount <= 0 || fullCount <= 0) return [null, 0, 0.0];
    const minN = Math.min(fullCount, linearCount);
    const maxN = Math.max(fullCount, linearCount);
    const groupSize = maxN < minN * 1.5 ? maxN : minN;
    if (groupSize <= 0) return [null, 0, 0.0];
    const numLinearGroups = Math.ceil(linearCount / groupSize);
    const rem = linearCount % groupSize;
    const padding = (groupSize - rem) % groupSize;
    const waste = linearCount ? padding / linearCount : 0.0;
    return [groupSize, numLinearGroups, waste];
  }

  function _iv(inner, k) { return Math.trunc(dget(inner, k, null) || 0); }

  function attnParamsSplit(inner) {
    const H = _iv(inner, "hidden_size");
    const nHeads = _iv(inner, "num_attention_heads");
    const kvHeads = _resolveKvHeads(inner);
    const headDim = _iv(inner, "head_dim") || (nHeads ? Math.floor(H / nHeads) : 0);
    const qDim = nHeads * headDim;
    const qOut = qDim * (dget(inner, "attn_output_gate", null) ? 2 : 1);
    const kvDim = kvHeads * headDim;
    return [H * qOut + 2 * H * kvDim, qDim * H];
  }

  function attnParams(inner) {
    const [qkv, o] = attnParamsSplit(inner);
    return qkv + o;
  }

  function ffnParams(inner) {
    const H = _iv(inner, "hidden_size");
    const moeInter = _iv(inner, "moe_intermediate_size") || _iv(inner, "intermediate_size");
    const nExperts = _iv(inner, "num_experts") || _iv(inner, "num_local_experts")
      || _iv(inner, "n_routed_experts") || _iv(inner, "moe_num_experts");
    const sharedInter = _iv(inner, "shared_expert_intermediate_size");
    const experts = (nExperts && moeInter) ? nExperts * 3 * H * moeInter : 0;
    const shared = sharedInter ? 3 * H * sharedInter : 0;
    const denseMlp = !nExperts ? 3 * H * _iv(inner, "intermediate_size") : 0;
    return [experts, shared, denseMlp];
  }

  function linearAttnParams(inner, numLinearLayers) {
    const H = _iv(inner, "hidden_size");
    if (!H || !numLinearLayers) return 0;
    const nvh = _iv(inner, "linear_num_value_heads");
    const vhd = _iv(inner, "linear_value_head_dim");
    const nkh = _iv(inner, "linear_num_key_heads");
    const khd = _iv(inner, "linear_key_head_dim");
    if (!(nvh && vhd)) return 0;
    const valueState = nvh * vhd;
    const convDim = (nkh && khd) ? khd * nkh * 2 + vhd * nvh : valueState;
    const ck = _iv(inner, "linear_conv_kernel_dim");
    const small = 2 * nvh * H + (ck ? convDim * ck : 0);
    const perLayer = H * (convDim + 2 * valueState) + small;
    return numLinearLayers * perLayer;
  }

  function w4a8PerChannelScaleGb(inner) {
    const H = _iv(inner, "hidden_size");
    const moeInter = _iv(inner, "moe_intermediate_size");
    const nExperts = _iv(inner, "num_experts") || _iv(inner, "num_local_experts")
      || _iv(inner, "n_routed_experts") || _iv(inner, "moe_num_experts");
    const layers = _iv(inner, "num_hidden_layers");
    if (!(H && moeInter && nExperts && layers)) return [0.0, {}];
    const outChannels = nExperts * (2 * moeInter + H);
    const b = layers * outChannels * 8;
    return [b / GIB, { routed_experts_gb: roundN(b / GIB, 4), mtp_gb: 0.0 }];
  }

  function w4a8ScaleOffsetGb(inner, hf) {
    const H = _iv(inner, "hidden_size");
    const layers = _iv(inner, "num_hidden_layers");
    if (!(H && layers)) return [0.0, {}];
    const groupSize = _iv(inner, "group_size") || 256;
    const moeInter = _iv(inner, "moe_intermediate_size") || _iv(inner, "intermediate_size");
    const denseInter = _iv(inner, "intermediate_size") || moeInter || 0;
    const nExperts = _iv(inner, "num_local_experts") || _iv(inner, "n_routed_experts")
      || _iv(inner, "num_experts") || _iv(inner, "moe_num_experts") || 0;
    const nShared = _iv(inner, "n_shared_experts");
    const firstKDense = _iv(inner, "first_k_dense_replace");
    const nDense = firstKDense;
    const nMoe = Math.max(0, layers - nDense);

    function perProjBytes(outSize, inSize) {
      if (!(outSize && inSize)) return 0;
      const groups = groupSize ? Math.floor(inSize / groupSize) : 0;
      const perOutput = 2 + 2 + 4;
      const perGroup = 2 + 8;
      return outSize * (perOutput + groups * perGroup);
    }

    const expertProj = perProjBytes(moeInter, H) * 2 + perProjBytes(H, moeInter);
    const routedB = nMoe * nExperts * expertProj;
    const denseProj = perProjBytes(denseInter, H) * 2 + perProjBytes(H, denseInter);
    const denseB = nDense * denseProj;
    const sharedB = nMoe * nShared * expertProj;

    const qLora = _iv(inner, "q_lora_rank");
    const kvLora = _iv(inner, "kv_lora_rank");
    const qkRope = _iv(inner, "qk_rope_head_dim");
    const qkNope = _iv(inner, "qk_nope_head_dim");
    const vHead = _iv(inner, "v_head_dim") || qkNope;
    const numHeads = _iv(inner, "num_attention_heads");
    let attnB = 0;
    if (qLora && kvLora && numHeads) {
      const qkvAOut = qLora + kvLora + qkRope;
      const qBOut = numHeads * (qkNope + qkRope);
      const kvBOut = numHeads * (qkNope + vHead);
      const oIn = numHeads * vHead;
      attnB = layers * (perProjBytes(qkvAOut, H) + perProjBytes(qBOut, qLora)
        + perProjBytes(kvBOut, kvLora) + perProjBytes(H, oIn));
    }
    let mtpB = 0;
    const mtpLayers = _iv(inner, "mtp_num_hidden_layers") || _iv(inner, "num_nextn_predict_layers");
    if (mtpLayers) {
      // Python 原式 `attn_b // layers if layers else 0 + n_experts*expert_proj + n_shared*expert_proj`
      // 三元表达式:layers>0 时仅取 attn 份,else 分支 = experts+shared 整体。照抄语义。
      mtpB = mtpLayers * (layers ? Math.floor(attnB / layers)
        : (0 + nExperts * expertProj + nShared * expertProj));
    }
    const totalB = routedB + denseB + sharedB + attnB + mtpB;
    const totalGb = totalB / GIB;
    const breakdown = {
      group_size: groupSize,
      routed_experts_gb: roundN(routedB / GIB, 4),
      dense_mlp_gb: roundN(denseB / GIB, 4),
      shared_expert_gb: roundN(sharedB / GIB, 4),
      attention_gb: roundN(attnB / GIB, 4),
      mtp_gb: roundN(mtpB / GIB, 4),
    };
    return [roundN(totalGb, 4), breakdown];
  }

  function visionParams(vc) {
    const vH = Math.trunc(dget(vc, "hidden_size", null) || 0);
    const vdepth = Math.trunc(dget(vc, "depth", null) || dget(vc, "num_hidden_layers", null) || 0);
    const vinter = Math.trunc(dget(vc, "intermediate_size", null) || vH * 4);
    const patch = Math.trunc(dget(vc, "patch_size", null) || 16);
    const inCh = Math.trunc(dget(vc, "in_channels", null) || 3);
    if (!(vH && vdepth)) return 0;
    const perLayer = 4 * vH * vH + 2 * vH * vinter;
    const patchEmbed = inCh * patch * patch * vH;
    return vdepth * perLayer + patchEmbed;
  }

  const W8A8_SELF_ATTN_QUANT_MODELS = ["qwen3.5"];
  const MTP_DRAFT_EMBED_MODELS = ["qwen3.5"];
  const W4A8_CHECKPOINT_LAYOUTS = {
    "qwen3.5-397b": {
      attn_qkv_i8: true, mtp_attn_bf16: true, shared_bf16: true,
      mtp_ffn_bf16: true, scale: "per_channel",
    },
  };

  /** 精细权重(GiB)。保持 Python 单函数三段早退结构:
   *  marketed_only → v4_marketed_gb(V4/MLA) → component_refined(Qwen 系)。 */
  function refineWeightGb(paramsB, quantBytes_, inner, hf, runtimeSpecTokens, model) {
    if (runtimeSpecTokens === undefined) runtimeSpecTokens = 0;
    if (model === undefined) model = "";
    const UNQUANT = 2.0;
    function _gib(paramsCount, bytesPerParam) { return paramsCount * bytesPerParam / GIB; }
    const baseGb = _gib(roundN(parseFloat(paramsB) * 1e9, 0), quantBytes_);
    const breakdown = {
      base_params_b: parseFloat(paramsB),
      quant_bytes: parseFloat(quantBytes_),
      unquant_bytes: UNQUANT,
      embedding_lm_head_params_b: 0.0,
      mtp_params_b: 0.0,
      vision_params_b: 0.0,
      weight_gb_marketed_only: roundN(baseGb, 4),
    };
    const innerEmpty = !inner || Object.keys(inner).length === 0;
    if (innerEmpty) return [baseGb, breakdown, "marketed_only"];

    const H = _iv(inner, "hidden_size");
    const vocab = _iv(inner, "vocab_size");
    const tied = Boolean(dget(inner, "tie_word_embeddings", null));
    const emb = (vocab && H) ? vocab * H : 0;
    const lmHead = tied ? 0 : emb;
    const embLmB = (emb + lmHead) / 1e9;
    breakdown.embedding_lm_head_params_b = roundN(embLmB, 4);

    const mtpLayers = _iv(inner, "mtp_num_hidden_layers") || _iv(inner, "num_nextn_predict_layers");
    const mtpEnabled = Boolean(mtpLayers && runtimeSpecTokens > 0);
    const keyL = (model || "").toLowerCase();
    const selfAttnQuant = (quantBytes_ === 1.0
      && W8A8_SELF_ATTN_QUANT_MODELS.some((a) => keyL.includes(a)));
    const mtpAttnB = mtpEnabled ? attnParams(inner) / 1e9 : 0.0;
    const [_expP, _shP, _dmP] = ffnParams(inner);
    const mtpFfnB = mtpEnabled ? (_expP + _shP + _dmP) / 1e9 : 0.0;
    const mtpFcB = (mtpEnabled && H) ? 2 * H * H / 1e9 : 0.0;
    const mtpDraftEmbedB = (mtpEnabled && MTP_DRAFT_EMBED_MODELS.some((a) => keyL.includes(a)))
      ? emb / 1e9 : 0.0;
    const mtpB = mtpAttnB + mtpFfnB + mtpFcB;
    breakdown.mtp_params_b = roundN(mtpB, 4);
    breakdown.mtp_draft_embed_params_b = roundN(mtpDraftEmbedB, 4);
    breakdown.mtp_runtime_enabled = runtimeSpecTokens > 0;

    let vc = dget(hf, "vision_config", null);
    if (!(typeof vc === "object" && vc !== null)) vc = dget(inner, "vision_config", null);
    const visionB = (typeof vc === "object" && vc !== null && Object.keys(vc).length > 0)
      ? visionParams(vc) / 1e9 : 0.0;
    breakdown.vision_params_b = roundN(visionB, 4);

    const totalLayers = _iv(inner, "num_hidden_layers");
    const [_fullL, numLinear] = totalLayers ? layerSplit(inner, totalLayers) : [0, 0];
    const linearAttnB = numLinear ? linearAttnParams(inner, numLinear) / 1e9 : 0.0;
    breakdown.linear_attn_params_b = roundN(linearAttnB, 4);

    if (!(embLmB || mtpB || visionB)) return [baseGb, breakdown, "marketed_only"];

    const B_TO_GIB = 1e9 / GIB;
    const rawCompress = dget(inner, "compress_ratios", null);
    const isV4 = Array.isArray(rawCompress) && rawCompress.length > 0;
    const isMla = Boolean(dget(inner, "kv_lora_rank", null) || dget(inner, "qk_nope_head_dim", null));
    if (isV4 || isMla) {
      const quantLlmGb = Math.max(0.0, parseFloat(paramsB) - embLmB) * quantBytes_;
      const embLmGb = embLmB * UNQUANT;
      const mtpGbV4 = mtpB * quantBytes_;
      const visionGbV4 = visionB * UNQUANT;
      let weightGb = quantLlmGb + embLmGb + mtpGbV4 + visionGbV4;
      breakdown.quant_llm_gb = roundN(quantLlmGb, 4);
      breakdown.embedding_lm_head_gb = roundN(embLmGb, 4);
      breakdown.mtp_gb = roundN(mtpGbV4, 4);
      breakdown.vision_gb = roundN(visionGbV4, 4);
      if (quantBytes_ <= 0.5) {
        const [scaleFullGb, scaleBreakdown] = w4a8ScaleOffsetGb(inner, hf);
        weightGb += scaleFullGb;
        breakdown.w4a8_scale_offset_gb = roundN(scaleFullGb, 4);
        breakdown.w4a8_scale_offset_breakdown = scaleBreakdown;
      }
      breakdown.weight_gb = roundN(weightGb, 4);
      return [weightGb, breakdown, "v4_marketed_gb"];
    }

    const numLayers = _iv(inner, "num_hidden_layers");
    const [routedPer, sharedPer, denseMlpPer] = ffnParams(inner);
    const routedB = (numLayers * routedPer) / 1e9;
    const sharedB = (numLayers * sharedPer) / 1e9;
    const denseMlpB = (numLayers * denseMlpPer) / 1e9;
    const fullAttnB = numLayers ? (numLayers - numLinear) * attnParams(inner) / 1e9 : 0.0;
    let layout = null;
    if (quantBytes_ <= 0.5) {
      for (const alias of Object.keys(W4A8_CHECKPOINT_LAYOUTS)) {
        if (keyL.includes(alias)) { layout = W4A8_CHECKPOINT_LAYOUTS[alias]; break; }
      }
    }
    const sharedPrice = (layout && layout.shared_bf16) ? UNQUANT : quantBytes_;
    const mtpFfnPrice = (layout && layout.mtp_ffn_bf16) ? UNQUANT : quantBytes_;
    const mtpAttnPrice = (layout && layout.mtp_attn_bf16) ? UNQUANT
      : (selfAttnQuant ? quantBytes_ : UNQUANT);
    const ffnGb = (routedB * quantBytes_ + sharedB * sharedPrice + denseMlpB * quantBytes_) * B_TO_GIB;
    let fullAttnGb;
    if (layout && layout.attn_qkv_i8) {
      const [qkvP, oP] = attnParamsSplit(inner);
      fullAttnGb = numLayers
        ? ((numLayers - numLinear) * (qkvP * 1.0 + oP * UNQUANT) / 1e9) * B_TO_GIB : 0.0;
    } else {
      const attnPrice = selfAttnQuant ? quantBytes_ : UNQUANT;
      fullAttnGb = fullAttnB * attnPrice * B_TO_GIB;
    }
    const linearAttnGb = linearAttnB * UNQUANT * B_TO_GIB;
    const embLmGb = embLmB * UNQUANT * B_TO_GIB;
    const mtpGb = (mtpAttnB * mtpAttnPrice + mtpFfnB * mtpFfnPrice
      + mtpFcB * UNQUANT + mtpDraftEmbedB * UNQUANT) * B_TO_GIB;
    const visionGb = visionB * UNQUANT * B_TO_GIB;
    const nExperts = _iv(inner, "num_experts") || _iv(inner, "num_local_experts")
      || _iv(inner, "n_routed_experts") || _iv(inner, "moe_num_experts");
    const gateB = (nExperts && H && numLayers) ? (numLayers * nExperts * H / 1e9) : 0.0;
    const gateGb = gateB * UNQUANT * B_TO_GIB;
    let weightGb = (ffnGb + fullAttnGb + linearAttnGb + embLmGb + mtpGb + visionGb + gateGb);
    if (quantBytes_ <= 0.5) {
      let scaleFullGb, scaleBreakdown;
      if (layout && layout.scale === "per_channel") {
        [scaleFullGb, scaleBreakdown] = w4a8PerChannelScaleGb(inner);
      } else {
        [scaleFullGb, scaleBreakdown] = w4a8ScaleOffsetGb(inner, hf);
      }
      weightGb += scaleFullGb;
      breakdown.w4a8_scale_offset_gb = roundN(scaleFullGb, 4);
      breakdown.w4a8_scale_offset_breakdown = scaleBreakdown;
    }
    breakdown.routed_experts_params_b = roundN(routedB, 4);
    breakdown.shared_expert_params_b = roundN(sharedB, 4);
    breakdown.dense_mlp_params_b = roundN(denseMlpB, 4);
    breakdown.full_attn_params_b = roundN(fullAttnB, 4);
    breakdown.router_gate_params_b = roundN(gateB, 4);
    breakdown.router_gate_gb = roundN(gateGb, 4);
    breakdown.quant_ffn_gb = roundN(ffnGb, 4);
    breakdown.full_attn_gb = roundN(fullAttnGb, 4);
    breakdown.linear_attn_gb = roundN(linearAttnGb, 4);
    breakdown.embedding_lm_head_gb = roundN(embLmGb, 4);
    breakdown.mtp_gb = roundN(mtpGb, 4);
    breakdown.vision_gb = roundN(visionGb, 4);
    breakdown.weight_gb = roundN(weightGb, 4);
    return [weightGb, breakdown, "component_refined"];
  }

  function _intOrNull(v) { return v ? Math.trunc(v) : null; }

  function buildModelProfile(model, quantization, modelConfigRaw, runtimeSpecTokens) {
    if (runtimeSpecTokens === undefined) runtimeSpecTokens = 0;
    const qbytes = quantBytes(quantization);
    let paramsB = paramsFromName(model);
    let source = paramsB !== null ? "model_params_b.json" : "";
    let hf = {};
    if (modelConfigRaw) {
      hf = unwrapModelConfig(modelConfigRaw);
      if (paramsB === null) {
        const est = estimateParamsFromHfConfig(hf);
        if (est !== null) { paramsB = est; source = "hf_config_estimate"; }
      }
    }
    if (paramsB === null) {
      throw new Error(
        `Cannot resolve params_b for model=${JSON.stringify(model)}; `
        + "add to references/model_params_b.json or provide model_config.json");
    }
    if (!source) source = "name_suffix";

    const inner = innerConfig(hf);

    const layers = Math.trunc(dget(inner, "num_hidden_layers", null) || 0) || null;
    const kvHeads = _resolveKvHeads(inner) || null;
    const hidden = Math.trunc(dget(inner, "hidden_size", null) || 0) || null;
    let headDim = null;
    let headDimSource = "derived";
    const explicitHeadDim = dget(inner, "head_dim", null);
    if (explicitHeadDim) {
      headDim = Math.trunc(explicitHeadDim) || null;
    }
    if (headDim) {
      headDimSource = "explicit";
    } else if (hidden && kvHeads) {
      const nHeads = Math.trunc(dget(inner, "num_attention_heads", null) || kvHeads);
      headDim = nHeads ? Math.floor(hidden / nHeads) : null;
      headDimSource = "derived";
    }
    const [numKvLayers, numKvLayersSource] = countKvLayers(inner, layers);
    const [_fullModel, numLinearAttn, _splitSrc] = layerSplit(inner, layers);
    const mtpNumLayers = _iv(inner, "mtp_num_hidden_layers")
      || _iv(inner, "num_nextn_predict_layers")
      || (_iv(inner, "num_mtp_modules") * (_iv(inner, "mtp_transformer_layers") || 1));
    // 仅在启用推测解码 (runtimeSpecTokens > 0) 时才把 MTP 层计入 fullCount / kv_group_size，
    // 避免 spec=0 时污染 Qwen3.5/3.6/3.8 等混合线性模型的 kv_group_size 与 kv_padding_waste。
    const fullCount = (numKvLayers || 0) + (runtimeSpecTokens > 0 ? mtpNumLayers : 0);
    const hasLinearAttention = numLinearAttn > 0;
    const [kvGroupSize, numLinearGroups, kvPaddingWaste] = computeHybridLayout(fullCount, numLinearAttn);
    const _attnSubtypes = countAttentionSubtypes(inner, layers, mtpNumLayers, numLinearAttn);
    const _modelType = dget(inner, "model_type", null) || dget(hf, "model_type", null);
    const _architectures = (function () {
      const a = dget(hf, "architectures", null) || dget(inner, "architectures", null);
      return Array.isArray(a) ? a.slice() : null;
    })();
    const _mtLower = String(_modelType || "").toLowerCase();
    const _lac = dget(inner, "linear_attn_config", null);
    const _isBailingHybrid = _mtLower === "bailing_hybrid";
    // BailingMoeV2_5ForCausalLM (Ling-2.5/2.6, Ring-2.5) 仅有 (num_heads/tp, head_dim, head_dim) 线性状态，
    // 没有 conv1d 状态（见 vllm/model_executor/models/bailing_moe_linear.py:794-812）；
    // 仅 BailingMoeV3ForCausalLM (Ling-3.0) 使用 KDA + short_conv_kernel_size=4。
    const _isBailingV25 = _isBailingHybrid
      && Array.isArray(_architectures)
      && _architectures.some((a) => /v2[_.]?5/i.test(String(a)))
      && !dget(inner, "short_conv_kernel_size", null);
    const _isKdaHybrid = Boolean((_lac && typeof _lac === "object" && Array.isArray(_lac.kda_layers) && _lac.kda_layers.length > 0)
      || (_isBailingHybrid && !_isBailingV25));
    const _kdaNumHeads = _lac ? _intOrNull(_lac.num_heads) : (_isBailingHybrid ? _intOrNull(dget(inner, "num_attention_heads", null)) : null);
    const _kdaHeadDim = _lac ? _intOrNull(_lac.head_dim) : (_isBailingHybrid ? headDim : null);
    const _kdaConvKernel = _lac
      ? _intOrNull(_lac.short_conv_kernel_size)
      : (_isBailingV25 ? 0 : (_isBailingHybrid ? (_intOrNull(dget(inner, "short_conv_kernel_size", null)) || 4) : null));
    const _linearNumKeyHeads = _intOrNull(dget(inner, "linear_num_key_heads", null)) || _kdaNumHeads;
    const _linearNumValueHeads = _intOrNull(dget(inner, "linear_num_value_heads", null)) || _kdaNumHeads;
    const _linearKeyHeadDim = _intOrNull(dget(inner, "linear_key_head_dim", null)) || _kdaHeadDim;
    const _linearValueHeadDim = _intOrNull(dget(inner, "linear_value_head_dim", null)) || _kdaHeadDim;
    const _rawConvKernel = _intOrNull(dget(inner, "linear_conv_kernel_dim", null));
    const _linearConvKernelDim = _rawConvKernel !== null ? _rawConvKernel : _kdaConvKernel;
    const _mambaSsmDtypeRaw = dget(inner, "mamba_ssm_dtype", null);
    const _mambaSsmDtype = _mambaSsmDtypeRaw !== null
      ? String(_mambaSsmDtypeRaw) : (_isKdaHybrid ? "float32" : null);
    const _sac = dget(inner, "sparse_attention_config", null);
    let _msaMeta = null;
    if (_sac && typeof _sac === "object" && (_sac.use_sparse_attention || Array.isArray(_sac.sparse_attention_freq))) {
      const freq = Array.isArray(_sac.sparse_attention_freq) ? _sac.sparse_attention_freq : null;
      let sparseLayers = 0;
      if (freq && layers) {
        for (let i = 0; i < Math.min(layers, freq.length); i++) if (Number(freq[i]) !== 0) sparseLayers++;
      } else {
        sparseLayers = Math.trunc(dget(inner, "sparse_attention_layers", null) || layers || 0);
      }
      if (sparseLayers > 0) {
        _msaMeta = {
          msa_sparse_layers: sparseLayers,
          msa_index_head_dim: Math.trunc(_sac.sparse_index_dim || dget(inner, "index_head_dim", null) || 128),
          msa_index_num_key_heads: Math.trunc(dget(inner, "index_num_key_heads", null) || 1),
        };
      }
    }
    const _sparseCfg = dget(inner, "sparse_config", null);
    let _step5Meta = null;
    if ((_sparseCfg && typeof _sparseCfg === "object" && _sparseCfg.enabled && _sparseCfg.proxy_dim)
        || _mtLower === "step5") {
      const proxyDim = Math.trunc((_sparseCfg && _sparseCfg.proxy_dim) || 256);
      const summaryStride = Math.trunc((_sparseCfg && (_sparseCfg.summary_stride || _sparseCfg.block_size)) || 8);
      if (proxyDim > 0 && summaryStride > 0) {
        _step5Meta = {
          step5_summary_proxy_dim: proxyDim,
          step5_summary_stride: summaryStride,
        };
      }
    }
    const [weightGb, weightBreakdown, weightSource] = refineWeightGb(
      parseFloat(paramsB), qbytes, inner, hf, runtimeSpecTokens, model);
    const isMoe = isMoeConfig(inner);
    const attn = (dget(inner, "kv_lora_rank", null) || dget(inner, "qk_nope_head_dim", null)) ? "mla" : "mha";

    const rawCompress = dget(inner, "compress_ratios", null);
    let compressRatios = null;
    if (Array.isArray(rawCompress)) {
      compressRatios = [];
      for (const r of rawCompress) compressRatios.push(Math.trunc(r));
    }
    const rawIndexerTypes = dget(inner, "indexer_types", null);
    let indexerTypes = null;
    if (Array.isArray(rawIndexerTypes)) {
      indexerTypes = [];
      for (const t of rawIndexerTypes) indexerTypes.push(String(t));
    }
    const mtpSpecTokens = Math.trunc(dget(inner, "num_speculative_tokens", null) || 0);
    const nRoutedExpertsCfg = dget(inner, "n_routed_experts", null)
      || dget(inner, "num_local_experts", null) || dget(inner, "num_experts", null)
      || dget(inner, "moe_num_experts", null);
    const numExpertsPerTokCfg = dget(inner, "num_experts_per_tok", null)
      || dget(inner, "moe_topk", null)
      || dget(inner, "num_experts_per_token", null)
      || dget(inner, "moe_top_k", null);

    const _isV41Profile = String(_modelType || "").toLowerCase() === "deepseek_v41"
      || (Array.isArray(_architectures) && _architectures.some((a) => String(a).includes("V41")));
    return {
      model: model,
      quantization: quantization,
      quant_bytes: qbytes,
      params_b: parseFloat(paramsB),
      params_source: source,
      weight_gb: weightGb,
      num_hidden_layers: layers,
      num_key_value_heads: kvHeads,
      head_dim: headDim,
      head_dim_source: headDimSource,
      hidden_size: hidden,
      num_kv_layers: numKvLayers,
      num_kv_layers_source: numKvLayersSource,
      is_moe: isMoe,
      attention_type: attn,
      weight_source: weightSource,
      weight_breakdown: weightBreakdown,
      mtp_num_layers: mtpNumLayers,
      num_linear_attn_layers: numLinearAttn,
      has_linear_attention: hasLinearAttention,
      kv_group_size: kvGroupSize,
      num_linear_groups: numLinearGroups,
      kv_padding_waste: roundN(kvPaddingWaste, 4),
      compress_ratios: compressRatios,
      sliding_window: _intOrNull(dget(inner, "sliding_window", null)),
      index_head_dim: _intOrNull(dget(inner, "index_head_dim", null)),
      qk_rope_head_dim: _intOrNull(dget(inner, "qk_rope_head_dim", null)),
      index_topk: _intOrNull(dget(inner, "index_topk", null)),
      index_n_heads: _intOrNull(dget(inner, "index_n_heads", null)),
      indexer_types: indexerTypes,
      // 量化细分:0731 的 checkpoint 是 fp8 权重 + FP4 experts,config 里带 expert_dtype。
      // 仅在 config 明确给出时输出,避免给所有模型平白增加空字段(golden 严格对拍)。
      ...(dget(inner, "expert_dtype", null) !== null
        ? { expert_dtype: dget(inner, "expert_dtype", null) } : {}),
      ...(dget(inner, "kv_cache_dtype", null) !== null
        ? { kv_cache_dtype: dget(inner, "kv_cache_dtype", null) } : {}),
      ...(dget(inner, "indexer_dtype", null) !== null
        ? { indexer_dtype: dget(inner, "indexer_dtype", null) } : {}),
      ...(_mambaSsmDtype !== null
        ? { mamba_ssm_dtype: _mambaSsmDtype } : {}),
      ...(dget(inner, "mamba_chunk_size", null) !== null
        ? { mamba_chunk_size: _intOrNull(dget(inner, "mamba_chunk_size", null)) } : {}),
      ...(dget(inner, "index_topk_freq", null) !== null
        ? { index_topk_freq: _intOrNull(dget(inner, "index_topk_freq", null)) } : {}),
      ...(dget(inner, "index_skip_topk_offset", null) !== null
        ? { index_skip_topk_offset: _intOrNull(dget(inner, "index_skip_topk_offset", null)) } : {}),
      ...(dget(inner, "index_topk_pattern", null) !== null
        ? { index_topk_pattern: dget(inner, "index_topk_pattern", null) } : {}),
      ...(_msaMeta || {}),
      ...(_step5Meta || {}),
      ...(_attnSubtypes || {}),
      ...(numExpertsPerTokCfg !== null
        ? { num_experts_per_tok: _intOrNull(numExpertsPerTokCfg) } : {}),
      ...(_modelType ? { model_type: _modelType } : {}),
      kv_lora_rank: _intOrNull(dget(inner, "kv_lora_rank", null)),
      qk_nope_head_dim: _intOrNull(dget(inner, "qk_nope_head_dim", null)),
      v_head_dim: _intOrNull(dget(inner, "v_head_dim", null)),
      mtp_num_speculative_tokens: mtpSpecTokens,
      max_position_embeddings: _intOrNull(dget(inner, "max_position_embeddings", null)),
      linear_num_key_heads: _linearNumKeyHeads,
      linear_num_value_heads: _linearNumValueHeads,
      linear_key_head_dim: _linearKeyHeadDim,
      linear_value_head_dim: _linearValueHeadDim,
      linear_conv_kernel_dim: _linearConvKernelDim,
      runtime_spec_tokens: Math.trunc(runtimeSpecTokens || 0),
      mtp_runtime_enabled: Boolean(runtimeSpecTokens && runtimeSpecTokens > 0),
      vocab_size: _intOrNull(dget(inner, "vocab_size", null)),
      q_lora_rank: _intOrNull(dget(inner, "q_lora_rank", null)),
      ...(_isV41Profile ? {
        o_lora_rank: _intOrNull(dget(inner, "o_lora_rank", null)),
        o_groups: _intOrNull(dget(inner, "o_groups", null)),
        model_type: _modelType,
        architectures: _architectures,
        kv_source_layer_ids: (function () {
          const a = dget(inner, "kv_source_layer_ids", null);
          return Array.isArray(a) ? a.map((x) => Math.trunc(x)) : null;
        })(),
        index_source_layer_ids: (function () {
          const a = dget(inner, "index_source_layer_ids", null);
          return Array.isArray(a) ? a.map((x) => Math.trunc(x)) : null;
        })(),
        candidate_source_layer_id: _intOrNull(dget(inner, "candidate_source_layer_id", null)),
        candidate_topk_blocks: _intOrNull(dget(inner, "candidate_topk_blocks", null)),
        candidate_block_size: _intOrNull(dget(inner, "candidate_block_size", null)),
        dspark_markov_rank: _intOrNull(dget(inner, "dspark_markov_rank", null)),
        dspark_target_layer_ids: (function () {
          const a = dget(inner, "dspark_target_layer_ids", null);
          return Array.isArray(a) ? a.map((x) => Math.trunc(x)) : null;
        })(),
      } : {}),
      ...(!_isV41Profile && dget(inner, "dspark_markov_rank", null) !== null
        ? { dspark_markov_rank: _intOrNull(dget(inner, "dspark_markov_rank", null)) } : {}),
      ...(!_isV41Profile && Array.isArray(dget(inner, "dspark_target_layer_ids", null))
        ? { dspark_target_layer_ids: dget(inner, "dspark_target_layer_ids", null).map((x) => Math.trunc(x)) } : {}),
      num_attention_heads: _intOrNull(dget(inner, "num_attention_heads", null)),
      n_routed_experts: _intOrNull(nRoutedExpertsCfg),
      n_shared_experts: _intOrNull(dget(inner, "n_shared_experts", null)),
      moe_intermediate_size: _intOrNull(dget(inner, "moe_intermediate_size", null)),
      first_k_dense_replace: _intOrNull(dget(inner, "first_k_dense_replace", null)),
      tie_word_embeddings: (dget(inner, "tie_word_embeddings", null) !== null)
        ? Boolean(inner.tie_word_embeddings) : null,
      layer_types: (function () {
        const lt = dget(inner, "layer_types", null);
        if (!Array.isArray(lt)) return null;
        const out = [];
        for (const t of lt) out.push(String(t));
        return out;
      })(),
    };
  }

  KVC.profile = {
    QUANT_BYTES, normalizeQuantKey, quantBytes, normalizeModelKeyProfile, paramsFromName,
    W8A8_SELF_ATTN_QUANT_MODELS, MTP_DRAFT_EMBED_MODELS, W4A8_CHECKPOINT_LAYOUTS,
    estimateParamsFromHfConfig, unwrapModelConfig, NON_KV_LAYER_TYPES, layerSplit,
    countKvLayers, computeHybridLayout, countAttentionSubtypes, attnParamsSplit, attnParams, ffnParams,
    linearAttnParams, w4a8PerChannelScaleGb, w4a8ScaleOffsetGb, visionParams,
    resolveKvHeads: _resolveKvHeads,
    refineWeightGb, buildModelProfile,
  };
})(globalThis);
