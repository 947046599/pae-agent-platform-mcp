/* pp.js — 移植自 kv-cache-analyse/scripts/kvcap/pp.py
   PP 分stage:层切片视图 + 每 stage 权重分解。
   vLLM 语义:world = dp × tp × pp;逐级连续层切片(显式分区或均衡缺省,
   余数进前级);emb 首级、lm_head+MTP 末级;并发 = min(各 stage) × dp。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { dget } = KVC.util;
  const B_TO_GIB = 1e9 / Math.pow(2, 30);

  function defaultPartition(totalLayers, pp) {
    if (pp <= 1 || totalLayers <= 0) return [totalLayers];
    const base = Math.floor(totalLayers / pp), rem = totalLayers % pp;
    const out = [];
    for (let i = 0; i < pp; i++) out.push(base + (i < rem ? 1 : 0));
    return out;
  }

  function resolvePartition(explicit, totalLayers, pp) {
    if (pp <= 1) return [totalLayers];
    if (!explicit) return defaultPartition(totalLayers, pp);
    const parts = explicit.map((x) => Math.trunc(x));
    if (parts.length !== pp) {
      throw new Error(`pp_layer_partition has ${parts.length} entries but pipeline_parallel_size=${pp}`);
    }
    const sum = parts.reduce((a, b) => a + b, 0);
    if (sum !== totalLayers) {
      throw new Error(`pp_layer_partition sums to ${sum} != num_hidden_layers ${totalLayers}`);
    }
    if (parts.some((p) => p <= 0)) throw new Error("pp_layer_partition entries must be positive");
    return parts;
  }

  /** 每 stage profile 视图:切 layer_types/compress_ratios/indexer_types,
   *  重算每 stage hybrid 组布局,MTP 仅末级。簿记在 _pp_stage。 */
  function stageViews(profile, partition) {
    const layerTypes = dget(profile, "layer_types", null);
    const compress = dget(profile, "compress_ratios", null);
    const indexer = dget(profile, "indexer_types", null);
    // checkpoint 尾部多出的 draft/MTP 条目(普通 MTP 1 条、0731 DSpark 3 条)不属于
    // 任何 target stage,切片后要单独记录,否则末级会丢掉 draft 的 KV 层元组与权重。
    const globalLayers = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
    const draftLayers = (Array.isArray(compress) && globalLayers > 0 && compress.length > globalLayers)
      ? compress.length - globalLayers : 0;
    const views = [];
    let start = 0;
    for (let idx = 0; idx < partition.length; idx++) {
      const count = partition[idx];
      const end = start + count;
      const first = idx === 0;
      const last = idx === partition.length - 1;
      const view = Object.assign({}, profile);   // 浅拷贝,数组替换
      view.num_hidden_layers = count;
      if (Array.isArray(layerTypes) && layerTypes.length > 0) {
        const sl = layerTypes.slice(start, end);
        let nonKv = 0;
        let sliding = 0;
        for (const t of sl) {
          const lt = String(t).toLowerCase();
          if (KVC.profile.NON_KV_LAYER_TYPES.has(lt)) nonKv++;
          else if (lt === "sliding_attention") sliding++;
        }
        view.layer_types = sl;
        view.num_kv_layers = sl.length - nonKv;
        view.num_linear_attn_layers = nonKv;
        view.num_kv_layers_source = "layer_types";
        if (sliding > 0) {
          view.sliding_attention_layers = sliding;
          view.full_attention_layers = view.num_kv_layers - sliding;
          if (!last) view.mtp_sliding_layers = 0;
        } else {
          delete view.sliding_attention_layers;
          delete view.full_attention_layers;
          delete view.mtp_sliding_layers;
        }
      } else if (dget(profile, "num_linear_attn_layers", null) > 0) {
        const totalL = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
        const mt = String(dget(profile, "model_type", null) || "").toLowerCase();
        const gs = mt === "bailing_hybrid" ? 5 : 4;
        const grouped = (mt === "bailing_hybrid" || mt === "kimi_linear")
          ? Math.floor(totalL / gs) * gs : totalL;
        let nonKv = 0;
        for (let li = start; li < end; li++) {
          if (li < grouped && (li + 1) % gs !== 0) nonKv++;
        }
        view.num_kv_layers = count - nonKv;
        view.num_linear_attn_layers = nonKv;
        view.has_linear_attention = nonKv > 0;
      } else {
        view.num_kv_layers = count;
        view.num_linear_attn_layers = 0;
      }
      if (Array.isArray(compress)) view.compress_ratios = compress.slice(start, end);
      const topkPat = dget(profile, "index_topk_pattern", null);
      const topkFreq = Math.trunc(dget(profile, "index_topk_freq", null) || 0);
      const topkOffsetRaw = dget(profile, "index_skip_topk_offset", null);
      const topkOffset = (topkOffsetRaw !== null && topkOffsetRaw !== undefined)
        ? Math.trunc(topkOffsetRaw) : 2;
      if (Array.isArray(indexer)) {
        view.indexer_types = indexer.slice(start, end);
      } else if (partition.length > 1) {
        if ((typeof topkPat === "string" || Array.isArray(topkPat)) && topkPat.length >= end) {
          view.index_topk_pattern = topkPat.slice(start, end);
        } else if (topkFreq > 1) {
          // 非首级 stage 不能直接套局部层号 0..count-1，须按全局层号展开后下发 indexer_types
          const slIdx = [];
          for (let g = start; g < end; g++) {
            slIdx.push(((Math.max(g - topkOffset + 1, 0) % topkFreq) === 0) ? "full" : "shared");
          }
          view.indexer_types = slIdx;
        }
      }
      if (!last) view.mtp_num_layers = 0;
      // draft 层(compress_ratios 尾部条目)只挂在末级
      view._pp_draft_layers = last ? draftLayers : 0;
      if (view.num_linear_attn_layers) {
        const fullCount = (view.num_kv_layers || 0) + (view.mtp_num_layers || 0);
        const [gs, ng, waste] = KVC.profile.computeHybridLayout(fullCount, view.num_linear_attn_layers);
        view.kv_group_size = gs;
        view.num_linear_groups = ng;
        view.kv_padding_waste = KVC.util.roundN(waste, 4);
      }
      view._pp_stage = {
        index: idx, start, end, first, last,
        has_emb: first, has_lm_head: last,
        mtp_layers: last ? Math.trunc(dget(profile, "mtp_num_layers", null) || 0) : 0,
      };
      views.push(view);
      start = end;
    }
    return views;
  }

  function embLmParts(inner) {
    const H = Math.trunc(dget(inner, "hidden_size", null) || 0);
    const vocab = Math.trunc(dget(inner, "vocab_size", null) || 0);
    const tied = Boolean(dget(inner, "tie_word_embeddings", null));
    const emb = (vocab && H) ? vocab * H / 1e9 : 0.0;
    const lm = tied ? 0.0 : emb;
    return [emb, lm];
  }

  /** 每 stage 权重分解(与 Python pp.stage_weight_breakdown 逐行对译)。
   *  component 路径:从全模型 breakdown 反推每层单价(refine 逐层线性);
   *  marketed 路径:body 按层数比例 + emb/lm/MTP 摆位(近似)。 */
  function stageWeightBreakdown(profile, stage, inner) {
    const bd = dget(profile, "weight_breakdown", null) || {};
    if (!bd || Object.keys(bd).length === 0) return null;
    const src = dget(profile, "weight_source", null) || "";
    const totalLayers = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
    const st = stage._pp_stage;
    const layers = st.end - st.start;
    const first = st.first, last = st.last;
    const mtpLayers = Math.trunc(dget(stage, "mtp_num_layers", null) || 0);

    const [embB, lmB] = embLmParts(inner);
    const quantBytes = parseFloat(dget(bd, "quant_bytes", null) || 1.0);
    const bodyFrac = totalLayers ? layers / totalLayers : 1.0;

    const out = {
      base_params_b: parseFloat(dget(bd, "base_params_b", null) || 0) * bodyFrac,
      quant_bytes: quantBytes,
      unquant_bytes: parseFloat(dget(bd, "unquant_bytes", null) || 2.0),
      embedding_lm_head_params_b: KVC.util.roundN((first ? embB : 0), 4) + KVC.util.roundN((last ? lmB : 0), 4),
      mtp_params_b: 0.0,
      vision_params_b: first ? parseFloat(dget(bd, "vision_params_b", null) || 0) : 0.0,
      weight_gb_marketed_only: KVC.util.roundN(parseFloat(dget(bd, "weight_gb_marketed_only", null) || 0) * bodyFrac, 4),
    };

    if (src === "component_refined") {
      const total = Math.trunc(dget(profile, "num_hidden_layers", null) || 0) || layers;
      const linearTotal = Math.trunc(dget(profile, "num_linear_attn_layers", null) || 0);
      const attnTotal = Math.max(0, total - linearTotal);
      const ffnPer = total ? (parseFloat(dget(bd, "routed_experts_params_b", null) || 0)
        + parseFloat(dget(bd, "shared_expert_params_b", null) || 0)
        + parseFloat(dget(bd, "dense_mlp_params_b", null) || 0)) / total : 0.0;
      const attnPer = attnTotal ? parseFloat(dget(bd, "full_attn_params_b", null) || 0) / attnTotal : 0.0;
      const linearPer = linearTotal ? parseFloat(dget(bd, "linear_attn_params_b", null) || 0) / linearTotal : 0.0;
      const gatePer = total ? parseFloat(dget(bd, "router_gate_params_b", null) || 0) / total : 0.0;
      const stageLinear = Math.trunc(dget(stage, "num_linear_attn_layers", null) || 0);
      const stageAttn = Math.max(0, layers - stageLinear);
      const ffnB = layers * ffnPer;
      const attnB = stageAttn * attnPer;
      const linearB = stageLinear * linearPer;
      const gateB = layers * gatePer;
      const mtpB = (last && mtpLayers) ? parseFloat(dget(bd, "mtp_params_b", null) || 0) : 0.0;
      const mtpDraftEmbedB = (last && mtpLayers) ? parseFloat(dget(bd, "mtp_draft_embed_params_b", null) || 0) : 0.0;
      const scaleFull = parseFloat(dget(bd, "w4a8_scale_offset_gb", null) || 0);
      const sb = dget(bd, "w4a8_scale_offset_breakdown", null) || {};
      const sMtp = (last && mtpLayers) ? parseFloat(dget(sb, "mtp_gb", null) || 0) : 0.0;
      const scaleGb = (scaleFull - sMtp) * bodyFrac + sMtp;

      const gib = (paramsB, price) => paramsB * price * B_TO_GIB;
      const keyL = (dget(profile, "model", null) || "").toLowerCase();
      // 与 Python pp.py 完全同构的定价逻辑(W8A8 scope 表 + w4a8 layout 表)
      const attnQuant = (quantBytes === 1.0
        && KVC.profile.W8A8_SELF_ATTN_QUANT_MODELS.some((a) => keyL.includes(a)));
      let layout = null;
      if (quantBytes <= 0.5) {
        for (const alias of Object.keys(KVC.profile.W4A8_CHECKPOINT_LAYOUTS)) {
          if (keyL.includes(alias)) { layout = KVC.profile.W4A8_CHECKPOINT_LAYOUTS[alias]; break; }
        }
      }
      let attnPrice;
      if (layout && layout.attn_qkv_i8) {
        const fullAttnGb = parseFloat(dget(bd, "full_attn_gb", null) || 0);
        attnPrice = (attnPer && attnTotal)
          ? fullAttnGb / (attnPer * attnTotal * B_TO_GIB) : 2.0;
      } else {
        attnPrice = attnQuant ? quantBytes : 2.0;
      }
      const routedGb = gib(ffnB, quantBytes);
      const attnGb = gib(attnB, attnPrice);
      const embLmGb = (first ? embB : 0) * 2.0 * B_TO_GIB + (last ? lmB : 0) * 2.0 * B_TO_GIB;
      const mtpGb = (last && mtpLayers) ? parseFloat(dget(bd, "mtp_gb", null) || 0) : 0.0;
      const gateGb = gib(gateB, 2.0);
      const weightGb = (routedGb + attnGb + gib(linearB, 2.0) + embLmGb + mtpGb + gateGb + scaleGb
        + (first ? parseFloat(dget(bd, "vision_gb", null) || 0) : 0.0));
      out.routed_experts_params_b = KVC.util.roundN(ffnB, 4);
      out.full_attn_params_b = KVC.util.roundN(attnB, 4);
      out.router_gate_params_b = KVC.util.roundN(gateB, 4);
      out.linear_attn_params_b = KVC.util.roundN(linearB, 4);
      out.mtp_params_b = KVC.util.roundN(mtpB, 4);
      out.mtp_draft_embed_params_b = KVC.util.roundN(mtpDraftEmbedB, 4);
      out.mtp_runtime_enabled = Boolean(dget(profile, "mtp_runtime_enabled", null));
      out.router_gate_gb = KVC.util.roundN(gateGb, 4);
      out.quant_ffn_gb = KVC.util.roundN(routedGb, 4);
      out.full_attn_gb = KVC.util.roundN(attnGb, 4);
      out.linear_attn_gb = KVC.util.roundN(gib(linearB, 2.0), 4);
      out.embedding_lm_head_gb = KVC.util.roundN(embLmGb, 4);
      out.mtp_gb = KVC.util.roundN(mtpGb, 4);
      out.vision_gb = KVC.util.roundN(first ? parseFloat(dget(bd, "vision_gb", null) || 0) : 0, 4);
      out.w4a8_scale_offset_gb = KVC.util.roundN(scaleGb, 4);
      out.weight_gb = KVC.util.roundN(weightGb, 4);
      out._pp_exact = true;
      return out;
    }

    // v4_marketed_gb / marketed_only:body 按层数比例 + 摆位
    const embLmFull = parseFloat(dget(bd, "embedding_lm_head_gb", null) || 0);
    const bodyFull = (parseFloat(dget(bd, "weight_gb", null) || 0)
      - embLmFull
      - parseFloat(dget(bd, "mtp_gb", null) || 0)
      - parseFloat(dget(bd, "vision_gb", null) || 0));
    const embPart = (embB + lmB) > 0 ? embLmFull * (embB / (embB + lmB)) : embLmFull / 2;
    const lmPart = embLmFull - embPart;
    const mtpFull = (last && mtpLayers) ? parseFloat(dget(bd, "mtp_gb", null) || 0) : 0.0;
    const weightGb = (bodyFull * bodyFrac
      + (first ? embPart : 0) + (last ? lmPart : 0)
      + mtpFull
      + (first ? parseFloat(dget(bd, "vision_gb", null) || 0) : 0));
    out.quant_llm_gb = KVC.util.roundN(bodyFull * bodyFrac, 4);
    out.embedding_lm_head_gb = KVC.util.roundN((first ? embPart : 0) + (last ? lmPart : 0), 4);
    out.mtp_gb = KVC.util.roundN(mtpFull, 4);
    out.vision_gb = KVC.util.roundN(first ? parseFloat(dget(bd, "vision_gb", null) || 0) : 0, 4);
    out.weight_gb = KVC.util.roundN(weightGb, 4);
    out._pp_exact = false;
    return out;
  }

  KVC.pp = { defaultPartition, resolvePartition, stageViews, stageWeightBreakdown, embLmParts };
})(globalThis);
