/* models.js — 模型结构库 PA_MODELS + 语义常量 PA_SEMANTICS（<script> 注入的全局常量）
 *
 * 注意：file:// 下浏览器禁止 fetch 本地 JSON，因此模型库以 JS 文件形式注入；
 * 新增模型 / 调整切分启发式 / 增删统计列，只需修改本文件。纯数据 + 少量展开函数。
 *
 * 全局不变量（现有模型与未来新增模型一律遵守，禁止按模型另写切分）：
 *   chunk 只按 `_compute_slot_mapping_kernel`（markers.slotMap）切开；没有该算子
 *   → 整段同一 chunk。连续多段（算子被断开）合成一次切点。PP 只看相邻两次之间
 *   层数是否为整模型的几分之一。
 *   每份 Profiling 的主模型 chunk 必须落到 Prefill 或 Decode，界面画对应方块。
   *   主模型 ArgMax 之后的投机（链起点→ArgMax 一步，步内可多 Gemma/RmsNorm）不计层，
   *   所有模型同一规则；识别不准时，chunk 前缀层符合某模型结构即可标出该模型。 */
(function (root) {
  'use strict';

  /* ---------------- 模型结构库 ----------------
   * 结构语义（对齐需求原文与 cc192 实测）：
   *   1 个模型层 = 1 条 parts 项 = 该卡上 1 个注意半层窗 + 1 个 MoE 半层窗
   *   （HcPre..HcPost 两窗，每层内「注意力阶段 + MoE 阶段」；窗口级 alternation
   *   由 seg/数据给出，非此处断言）。
   *   blocks[i] = { repeat: n, parts: [['SWA',1],...] } → 该块重复 n 次，
   *   每次按 parts 顺序追加层；parts 项 [type, cnt] = 连续 cnt 层同 type。
   *   layers == Σ(repeat × Σparts.cnt)，按块展开即层序（每层 attention 类型）：
   *     Flash: SWA×2（前 2 层）→ 自第 3 层起 C4A 与 C128A 交替
   *          = (C4A,C128A)×20 + C4A 收尾 = C4A×21 + C128A×20 + SWA×2 = 43 层
   *     Pro:   SWA×2 + (C4A,C128A)×29 + C4A = C4A×30 + C128A×29 + SWA×2 = 61 层
   * 层型序除按 blocks 展开的位置口径外，另按窗内算子证据校验（Indexer→C4A /
   *   Compressor→C128A，markers.hc）：不符仅告警不降级匹配（dataset.hcStructureCheck）。
   * typeHints 仅供「未知模型」时对层窗 body 内算子做类型灰字猜测，不参与结构断言 */
  var PA_MODELS = [
    /* chain：该模型的层窗来自哪条算子链（seg.scheme 同族词）——'hc'（HcPre/HcPost）
     * / 'glm'（GLM 算子链）/ 'qwen'（GemmaRmsNorm 模块链）/ 'mm3' / 'step'（A5-Step）。PP 前缀分片匹配
     * （dataset.ppPrefixMatch）按此门控：单卡分片层数撞别的族时不算命中
     * （如 20 层 GLM 分片 = ceil(78/4)，也落在 DeepSeek-Pro 的 ceil(61/3) 区间内）。
     * GLM5.1 与 GLM5.2 同 78 层同 glm 链：5.1 = 3 单窗+75 对窗，5.2 = 78 对窗
     * + DSA/SFA 周期，formMatches 双向互斥。 */
    {
      id: 'DeepSeek-V4-Flash',
      chain: 'hc',
      layers: 43,
      blocks: [
        { repeat: 2,  parts: [['SWA', 1]] },
        { repeat: 20, parts: [['C4A', 1], ['C128A', 1]] },
        { repeat: 1,  parts: [['C4A', 1]] }
      ],
      typeHints: {
        SWA: ['SparseAttention', 'FlashAttentionScore', 'FlashAttn', 'PagedAttention', 'Fmha', 'Attn'],
        C4A: ['C4A', 'C4', 'FusedAttention', 'Mla', 'DecodeAttn', 'LightningIndexer', 'VllmQuantLightningIndexer'],
        C128A: ['C128A', 'C128', 'FusedAttention', 'Mla', 'DecodeAttn', 'Compressor'],
        MoE: ['Moe', 'MoE', 'MegaMoe', 'Experts', 'GatedFFN', 'FFN']
      }
    },
    {
      id: 'DeepSeek-V4-Pro',
      chain: 'hc',
      layers: 61,
      blocks: [
        { repeat: 2,  parts: [['SWA', 1]] },
        { repeat: 29, parts: [['C4A', 1], ['C128A', 1]] },
        { repeat: 1,  parts: [['C4A', 1]] }
      ],
      typeHints: {
        SWA: ['SparseAttention', 'FlashAttentionScore', 'FlashAttn', 'PagedAttention', 'Fmha', 'Attn'],
        C4A: ['C4A', 'C4', 'FusedAttention', 'Mla', 'DecodeAttn', 'LightningIndexer', 'VllmQuantLightningIndexer'],
        C128A: ['C128A', 'C128', 'FusedAttention', 'Mla', 'DecodeAttn', 'Compressor'],
        MoE: ['Moe', 'MoE', 'MegaMoe', 'Experts', 'GatedFFN', 'FFN']
      }
    },
    /* GLM5.1：78 层 = 前 3 层 Dense（稠密 FFN，整层单窗）+ 75 层 DSA+MoE
     * （DSA 注意半层 + MoE 半层，对窗）。singleTypes 声明「整层单窗」的层型，
     * 匹配时除层数外还校验单位形态（3 单窗 + 75 对窗），详见 dataset.matchModel。
     * 层窗边界来自 GLM 算子链（RmsNorm/AddRmsNormBias/QuantBatchMatmulV3/
     * MatmulCommon_MatMulV2，见 SEMANTICS.markers.glm），非 HcPre/HcPost。 */
    {
      id: 'GLM5.1',
      chain: 'glm',
      layers: 78,
      blocks: [
        { repeat: 3, parts: [['Dense', 1]] },
        { repeat: 75, parts: [['DSA', 1]] }
      ],
      singleTypes: ['Dense'],
      typeHints: {
        Dense: ['SwiGLU', 'Gelu'],
        DSA: ['LightningIndex', 'SparseFlashAttention'],
        MoE: ['MoeGatingTopK', 'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    /* GLM5.2：78 层 + 1 MTP（不计层）= 3×(DSA+FFN) + 18×(3×(SFA+MoE)+1×(Indexer+SFA+MoE))
     * + 3×(SFA+MoE)。与 GLM5.1 同 78 层同 glm 链，靠单位形态区分：5.1 = 3 单窗 Dense
     * + 75 对窗；5.2 = 全对窗（DSA+FFN 亦注意+FFN 对窗，非 Dense 整层单窗）。
     * 层型序：DSA×3 → 18×(SFA×3 + DSA×1) → SFA×3（DSA = LightningIndex(er)+SFA，
     * SFA = SparseFlashAttention 无 Indexer）。前处理 = IndexAiCore_Index ~ 首个
     * RmsNorm（preIndex）；投机 MTP 模糊识别（Indexer+SFA+MoE → ArgMax）。
     * leadingSingles:3 = 前 3 层 DSA+FFN 若未切对窗（形态像 5.1 的 Dense 单窗）
     * 仍可命中；与 5.1 的互斥靠 Indexer 周期（5.1 每层 DSA 均有 LightningIndex）。 */
    {
      id: 'GLM5.2',
      chain: 'glm',
      layers: 78,
      blocks: [
        { repeat: 3,  parts: [['DSA', 1]] },
        { repeat: 18, parts: [['SFA', 3], ['DSA', 1]] },
        { repeat: 3,  parts: [['SFA', 1]] }
      ],
      unitForm: 'pair',
      leadingSingles: 3,
      preIndex: true,
      typeHints: {
        DSA: ['LightningIndex'],
        SFA: ['SparseFlashAttention'],
        FFN: ['QuantMatmul'],
        MoE: ['MoeGatingTopK', 'MoeInitRoutingCustom', 'MoeTokenUnpermute',
              'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    /* Qwen3.5-27B：48 层 Dense 混合注意。主模型结构（kernel_details 算子链）：
     *   前处理 = aclnnIndex_IndexAiCore_Index ~ 首个 GemmaRmsNorm（缺 Index 回退 Cast）；
     *     chunk 起点 = Index 后的 _compute_slot_mapping_kernel；
     *   LinearAttention 层（注意+FFN 对窗，层 1 注意起 = GemmaRmsNorm，层 2 起 = ANB）：
     *     GemmaRmsNorm|ANB ~ AddRmsNormBias = GDN Attention（Conv1D / ChunkGatedDelta，
     *     allreduce 收 GDN）；AddRmsNormBias ~ 下一 ANB = FFN（QuantMatmul + allreduce）；
     *     连续 3 层 LA；
     *   FullAttention 层（第 4 层 = AddRmsNormBias）：
     *     ANB ~ ANB = GQA（FusedInferAttentionScore + allreduce）+ ANB ~ ANB = FFN
     *     （QuantMatmul + allreduce），每周期 1 层 FA；
     *   以上 3×LA+1×FA 为一周期，重复 12 次 = 48 层；
     *   后处理 = 末层后 AddRmsNormBias ~ matmulv2（o 矩阵）~ ArgMaxV2（tail，不计层）。
     *   投机 = GemmaRmsNorm 起 GQA（QuantMatmul / split_qkv_rmsnorm_mrope /
     *     FusedInferAttention）+ FFN（ANB / QuantBatchMatmul / SwiGlu / allreduce），
     *     重复 n 次 = n 步；不得并入下一 chunk（Index+slot_mapping 硬断）。
     * 切窗见 SEMANTICS.markers.qwen；unitForm:'pair' + denseFFN（后半无 MoE 证据）
     * + 层序 LA/FA 周期校验。Qwen3.6-27B 为同结构 16 周期（64 层）；35B/122B/397B
     * 为同链 MoE 变体，见下方。 */
    {
      id: 'Qwen3.5-27B',
      chain: 'qwen',
      layers: 48,
      blocks: [
        { repeat: 12, parts: [['LA', 3], ['FA', 1]] }
      ],
      unitForm: 'pair',
      denseFFN: true,
      preIndex: true,
      typeHints: {
        LA: ['GemmaRmsNorm', 'ChunkGatedDelta', 'ChunkGateDelta', 'CausalConv1D', 'Conv1D',
             'GDN', 'Gdn', 'DeltaNet', 'DeltaRule', 'GatedDelta', 'LinearAttention'],
        FA: ['FusedInferAttentionScore'],
        FFN: ['FFN', 'SwiGLU', 'Swiglu', 'MatMul', 'Matmul'],
        MoE: []
      }
    },
    /* Qwen3.6-27B：与 3.5-27B 同一套 GemmaRmsNorm/AddRmsNormBias 模块链、同一周期
     * [LA×3 + FA×1]、同一 Dense FFN；仅周期数 12→16（多 16 层）= 64 层
     * （LA×48 + FA×16）。库序在 3.5-27B 之后，48 层 Dense 仍命中 3.5。 */
    {
      id: 'Qwen3.6-27B',
      chain: 'qwen',
      layers: 64,
      blocks: [
        { repeat: 16, parts: [['LA', 3], ['FA', 1]] }
      ],
      unitForm: 'pair',
      denseFFN: true,
      preIndex: true,
      typeHints: {
        LA: ['GemmaRmsNorm', 'ChunkGatedDelta', 'ChunkGateDelta', 'CausalConv1D', 'Conv1D',
             'GDN', 'Gdn', 'DeltaNet', 'DeltaRule', 'GatedDelta', 'LinearAttention'],
        FA: ['FusedInferAttentionScore'],
        FFN: ['FFN', 'SwiGLU', 'Swiglu', 'MatMul', 'Matmul'],
        MoE: []
      }
    },
    /* Qwen3.5-35B/122B/397B（MoE 结构）：与 27B 同一套 GemmaRmsNorm/AddRmsNormBias
     * 模块链、同一周期 [LA×3 + FA×1] = 10×(3×(GDN+MoE)+1×(GQA+MoE))，差异仅在后半
     * 模块由 FFN 换成 MoE（窗内含 MoeGatingTopK 及 MoeTokenUnpermute /
     * DispatchFFNCombine（旧版 Dispatch+Combine 两算子）/ MegaMoE 全融合，见
     * markers.qwen.moeHints）——moeFFN 声明，匹配时按对窗 w1 的 MoE 证据多数表决：
     * 27B 与 122B 同为 48 层，正靠此区分 Dense/MoE。
     * 层数：35B = 10 周期 40 层、122B = 12 周期 48 层、397B = 15 周期 60 层
     * （15×4=60；需求原文「15*4=48层」为笔误——122B 已占 48 层，397B 以周期数为准）。
     * 前处理 = Index ~ 首个 GemmaRmsNorm（preIndex；缺 Index 回退 Cast）；
     *   chunk 起点 = `_compute_slot_mapping_kernel`（下一 Prefill chunk 或 Decode）。
     * Prefill / Decode：算子名证据（ChunkGatedDeltaRule vs RecurrentGatedDeltaRule）
     *   优先；Decode 的前处理+主模型+后处理耗时明显小于 Prefill → 时长兜底。
     * GQA 证据（Prefill/Decode 相同）：注意模块内 FusedInferAttentionScore。
     * Qwen 投机推理（MTP，3.5-27B/3.6-27B/35B/122B/397B 同一规则）：主模型 ArgMax 之后 n 步。
     * 一步 = GemmaRmsNorm 起 → ArgMaxV2 止（步内可有多个 Gemma）；35B 草稿常见
     * GQA+MoE，27B 草稿常见 GDN+FFN。seg 打 spec/specStep，不计主模型层数。 */
    {
      id: 'Qwen3.5-35B',
      chain: 'qwen',
      layers: 40,
      blocks: [
        { repeat: 10, parts: [['LA', 3], ['FA', 1]] }
      ],
      unitForm: 'pair',
      moeFFN: true,
      preIndex: true,
      typeHints: {
        LA: ['GemmaRmsNorm', 'ChunkGatedDelta', 'ChunkGateDelta', 'CausalConv1D', 'Conv1D',
             'GDN', 'Gdn', 'DeltaNet', 'DeltaRule', 'GatedDelta', 'LinearAttention'],
        FA: ['FusedInferAttentionScore'],
        MoE: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    {
      id: 'Qwen3.5-122B',
      chain: 'qwen',
      layers: 48,
      blocks: [
        { repeat: 12, parts: [['LA', 3], ['FA', 1]] }
      ],
      unitForm: 'pair',
      moeFFN: true,
      preIndex: true,
      typeHints: {
        LA: ['GemmaRmsNorm', 'ChunkGatedDelta', 'ChunkGateDelta', 'CausalConv1D', 'Conv1D',
             'GDN', 'Gdn', 'DeltaNet', 'DeltaRule', 'GatedDelta', 'LinearAttention'],
        FA: ['FusedInferAttentionScore'],
        MoE: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    {
      id: 'Qwen3.5-397B',
      chain: 'qwen',
      layers: 60,
      blocks: [
        { repeat: 15, parts: [['LA', 3], ['FA', 1]] }
      ],
      unitForm: 'pair',
      moeFFN: true,
      preIndex: true,
      typeHints: {
        LA: ['GemmaRmsNorm', 'ChunkGatedDelta', 'ChunkGateDelta', 'CausalConv1D', 'Conv1D',
             'GDN', 'Gdn', 'DeltaNet', 'DeltaRule', 'GatedDelta', 'LinearAttention'],
        FA: ['FusedInferAttentionScore'],
        MoE: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    /* MiniMax-M3：60 层 = 前 3 层 FullAttention（GQA + Partial RoPE + SwiGLU，
     * 整层单窗）+ 57 层 SparseAttention+MoE（注意半层 + MoE 半层，对窗）——
     * 与 GLM5.1 同构的混合形态（3 单窗 + 57 对窗），matchModel 形态逐位校验。
     * 层窗来自 mm3 链（连续 GemmaRmsNorm 对 = FA 层起 / AddRmsNormBias = SA 半层界，
     * 见 SEMANTICS.markers.mm3）。Qwen3.5-397B 同为 60 层 MoE 但全对窗（LA+FA 周期），
     * 靠单位形态 + 链族门控（chain:'mm3'）双向区分。moeFFN 声明后半为 MoE
     * （run 路径 Dense/MoE 表决 + UI 阶段名）。 */
    {
      id: 'MiniMax-M3',
      chain: 'mm3',
      layers: 60,
      blocks: [
        { repeat: 3,  parts: [['FA', 1]] },
        { repeat: 57, parts: [['SA', 1]] }
      ],
      singleTypes: ['FA'],
      moeFFN: true,
      typeHints: {
        FA: ['FusedInferAttentionScore', 'ClippedSwiglu', 'SwiGLU', 'Swiglu'],
        SA: ['MsaIndexScore', 'SparseAttentionScore', 'split_qkv_rmsnorm_rope'],
        MoE: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Experts']
      }
    },
    /* A5-Step：47 层 = 11×(DSA×3 + SFA×1) + DSA×3。全对窗（unitForm:'pair'）。
     *   DSA 层 = 全注意（FusedInferAttentionScore）+ Dense FFN（swiglustep + MatMulV3 + allReduce）；
     *   SFA 层 = 稀疏注意（indexer/csa/sparse_attn_prefill）+ MoE（GatingTopK / GroupedMatmul /
     *     MoeInitRouting / MoeFinalizeRouting + reduceScatter）。
     * 层窗来自 step 链（首层 RmsNorm 起链，其后模块界 = _fused_add_rms_norm_cast_kernel
     * 交替注意/FFN·MoE；见 SEMANTICS.markers.step）。前处理 = 连续
     * _compute_slot_mapping_kernel ~ 首个 RmsNorm；后处理 = 第 47 层结束后至下一
     * slot_mapping（同一 chunk）。链族门控 chain:'step'，与 GLM 的 DSA/SFA 周期互不干扰。 */
    {
      id: 'A5-Step',
      chain: 'step',
      layers: 47,
      blocks: [
        { repeat: 11, parts: [['DSA', 3], ['SFA', 1]] },
        { repeat: 3,  parts: [['DSA', 1]] }
      ],
      unitForm: 'pair',
      typeHints: {
        DSA: ['FusedInferAttentionScore'],
        SFA: ['sparse_attn_prefill', 'indexer_qkz', 'csa_prefill', 'indexer_logits'],
        FFN: ['swiglustep', 'MatMulV3'],
        MoE: ['MoeGatingTopK', 'MoeInitRoutingV3', 'GroupedMatmul', 'MoeTokenUnpermute',
              'MoeFinalizeRouting', 'DynamicMxQuant']
      }
    }
  ];

  /* ---------------- 语义常量 ----------------
   * markers: 层/主模型边界标记算子。匹配规则（seg.js 使用）：
   *   layerStart/layerEnd: Name 精确等于该值，或 startsWith(value + '_')——
   *     实测新工具链 A2 组为 'HcPre_<hash>_0' 哈希后缀形态（js/models.js 头部注释）。
   *   mainStart/mainEnd/mainEndAlt: Name 包含子串（实测 pp0 为精确 'GeScalar_CastAiCore_Cast'、
   *     pp3 为 'aclnnGeScalar_CastAiCore_Cast'，子串兼容两者） */
  var PA_SEMANTICS = {
    markers: {
      layerStart: { kind: 'exact', value: 'HcPre' },
      layerEnd:   { kind: 'exact', value: 'HcPost' },
      mainStart:  { kind: 'contains', value: 'GeScalar_CastAiCore_Cast' },
      mainEnd:    { kind: 'contains', value: 'ArgMaxV2AiCore_ArgMaxV2' },
      mainEndAlt: { kind: 'contains', value: 'ArgMax' }, // 旧工具链回退（命中时 warning）
      /* 跨族、现有与未来模型共用的唯一 chunk 切分算子。seg 只按此切开
       * Prefill/Decode；无该算子 → 同一 chunk。投机不得并入下一主 chunk。 */
      slotMap:    { kind: 'contains', value: '_compute_slot_mapping_kernel' },
      /* DeepSeek（hc 链）结构证据标记（markers.hc；Name 子串包含）：
       *   preStart = aclnnIndex_IndexAiCore_Index —— 前处理起始锚（IndexCheck
       *     不含 'IndexAiCore_Index' 子串，天然消歧）。hc 前处理 = 该算子 ~ 首窗
       *     HcPre；缺失时回退 Cast（dataset.buildWhole，合法版本差异不告警）。
       *   indexer/compressor/sparseAttn = 层型证据（seg.js 窗内算子抽样）：
       *     C4A   = 含 Indexer（VllmQuantLightningIndexer 等，版本名不同但都带
       *             'Indexer' 字样；aclnnIndex_Index* 前处理算子无 'Indexer'
       *             子串且在 HcPre/HcPost 窗外，双重防误判）+ Compressor + SparseAttn；
       *     C128A = Compressor + SparseAttn、无 Indexer（与 C4A 的核心区别）；
       *     SWA   = SparseAttn（+Matmul）、无 Indexer/Compressor。
       *   moeHints = MoE 半层窗证据，4 种版本形态：MegaMoE 全融合（新）/
       *     MoeTokenUnpermute / DispatchFFNCombine / Dispatch+Combine 两算子
       *     （旧版，通常 = MC2 未启用）——实测形态聚合后界面展示（summary.moeForm）。
       *   moeForms = 形态判定子串（seg.js 窗内 Name 小写包含；行内按数组序先命中先归，
       *     DispatchFFNCombine 名内同时含 Dispatch/Combine 子串，须先于两者判定）。
       *     窗级优先级：MegaMoE > MoeTokenUnpermute > DispatchFFNCombine >
       *     dispatch+combine 同窗成对（'Dispatch+Combine'，= MC2 未启用）。 */
      hc: {
        preStart:   { kind: 'contains', value: 'IndexAiCore_Index' },
        indexer:    { kind: 'contains', value: 'Indexer' },
        compressor: { kind: 'contains', value: 'Compressor' },
        sparseAttn: { kind: 'contains', value: 'SparseAttn' },
        moeHints: ['MegaMoE', 'MegaMoe', 'MoeGatingTopK', 'MoeTokenUnpermute',
                   'DispatchFFNCombine', 'Dispatch', 'Combine'],
        moeForms: {
          mega:        ['MegaMoE', 'MegaMoe'],       // 全融合（两种拼写）
          unpermute:   ['MoeTokenUnpermute'],
          dispatchFfn: ['DispatchFFNCombine'],
          dispatch:    ['Dispatch'],                  // 与 combine 同窗成对 → 两算子形态
          combine:     ['Combine']
        }
      },
      /* GLM 工具链层结构标记（kernel_details.csv 算子链；均为 Name 子串包含）。
       * 两代工具链（seg.js 按事件结构自动判别，A3 优先）：
       *   A2（单 ANB 层）：Dense 层（整层单窗）  = [Slice(可选)|RmsNorm 起 → AddRmsNormBias 之后的
       *     MatmulCommon_MatMulV2 止]；DSA+MoE 层（对窗） = DSA 半层 [Slice(可选)|RmsNorm 起 →
       *     QuantBatchMatmulV3 止] + MoE 半层 [AddRmsNormBias 起 → MatmulCommon_MatMulV2 止]。
       *   A3（双 ANB 层，实测【GLM5.1】Prefill-PP4DP1TP8-A3双机）：每层 2 个 AddRmsNormBias
       *     （后注意 #1 / 后 FFN·MoE #2）；MM2 改名 MatMulCommon_MatMulV2 且只在注意半层内
       *     出现、QBM3 每层多个、Slice 层中间也有 —— 三者均不再作边界。切窗：
       *     注意半层 [RmsNorm 起 → ANB#1 起) + 后半 [ANB#1 → ANB#2 止]；后半含 MoE 提示
       *     算子 → DSA 对窗，否则 Dense 整层单窗；每 chunk 末层实测无 ANB#2 → 兜底封窗。
       *   GLM5.2 扩展：DSA+FFN 半层界 = AddRmsNorm（非 Bias，可与 DynamicQuantV2 融合，
       *     ffnStart；后半 QuantMatmul = ffnHints）→ 注意+FFN 对窗（非 Dense 单窗）；
       *     层型证据 indexer/sfa（LightningIndexer → DSA，仅 SparseFlashAttention → SFA）；
       *     MoE 形态 moeForms 同 hc（MegaMoE / Unpermute / DispatchFFNCombine /
       *     Dispatch+Combine = MC2 未启用）；ArgMax 断主模型，其后模糊 MTP。
       *   norm.exclude：AddRmsNorm（含 Bias）名内含 RmsNorm，须排除以免误判层起点
       *   （层内 KvRmsNormRopeCache 亦含 RmsNorm——A3 以「首个 RmsNorm 为准」吸收，无需排除）。
       *   moeHints：AddRmsNormBias 之后出现这些算子 → 该层后半为 MoE（区分 Dense 单窗
       *   与 QBM3 缺失的 DSA 回退）；Dispatch/Combine 兼容新旧版本（旧版 Dispatch+Combine
       *   两算子 / 新版 MegaMoE 全融合）。 */
      glm: {
        slice:   { kind: 'contains', value: 'Contiguous_Slice' },
        /* exclude AddRmsNorm（含 AddRmsNormBias）：FFN 起始 AddRmsNorm 不得当层起
         * RmsNorm；Bias 本就含子串 AddRmsNorm，一处排除覆盖两者。 */
        norm:    { kind: 'contains', value: 'RmsNorm', exclude: 'AddRmsNorm' },
        addNorm: { kind: 'contains', value: 'AddRmsNormBias' },
        /* ffnStart = AddRmsNorm（非 Bias；可与 DynamicQuantV2 融合，名内仍带
         * AddRmsNorm）——DSA+FFN 注意/FFN 半层界（GLM5.2 前 3 层）。 */
        ffnStart:{ kind: 'contains', value: 'AddRmsNorm', exclude: 'AddRmsNormBias' },
        attnEnd: { kind: 'contains', value: 'QuantBatchMatmulV3' },
        tailEnd: { kind: 'contains', value: 'MatmulCommon_MatMulV2' },
        indexer: { kind: 'contains', value: 'LightningIndex' },
        sfa:     { kind: 'contains', value: 'SparseFlashAttention' },
        ffnHints: ['QuantMatmul'],
        moeHints: ['MoeGatingTopK', 'MoeInitRoutingCustom', 'MoeTokenUnpermute',
                   'DispatchFFNCombine', 'MegaMoE', 'Dispatch', 'Combine'],
        moeForms: {
          mega:        ['MegaMoE', 'MegaMoe'],
          unpermute:   ['MoeTokenUnpermute'],
          dispatchFfn: ['DispatchFFNCombine'],
          dispatch:    ['Dispatch'],
          combine:     ['Combine']
        }
      },
      /* Qwen 工具链层结构标记（kernel_details.csv 算子链；均为 Name 子串包含）：
       *   gemma：GemmaRmsNorm —— 链起点（主模型首层；27B 前处理终于此）；
       *   addNorm：AddRmsNormBias —— 模块边界。相邻边界之间为一个模块：注意模块
       *     （GDN 线性注意 / GQA 全注意）与 FFN/MoE 模块严格交替成对；模块终点 =
       *     边界算子前一行的 Start+Duration（前序行结束时刻的最大值，不越过
       *     下一边界起点）。层 2 起注意模块亦以 ANB 起（不再出现 GemmaRmsNorm）。
       *     主模型末再一个 ANB 至 ArgMaxV2 = 后处理（tail，不计层）；
       *   faHint：FusedInferAttentionScore —— 注意模块内出现 → FullAttention GQA
       *     （Prefill / Decode 同算子，不用 PromptFlashAttention / PagedAttention 判层型）；
       *   laHints：LinearAttention GDN 证据 —— ChunkGateDelta / ChunkGatedDelta
       *     （计算核，版本融合名不同）+ CausalConv1D/CausalConv1d + fused_gdn_gating /
       *     recompute_w_u_fwd（35B 20260903 融合核）；旧名 GdnUpdate 兜底。
       *     窗记 la，与 fa 互斥判别周期 [LA×3+FA×1]；
       *   ffnHints：Dense FFN 证据（SwiGLU / QuantMatmul / QuantBatchMatmul / MatMul），
       *     27B 后半模块与投机 FFN；
       *   moeHints：MoE 证据算子（模块内出现 → 窗记 moe，区分 27B Dense FFN
       *     与 35B/122B/397B MoE）——MoeGatingTopK + TokenUnpermute / 旧版
       *     Dispatch+Combine / MegaMoE。
       *   slotMap：_compute_slot_mapping_kernel —— 下一 Prefill chunk 或 Decode 起点
       *     （投机段不得并入下一 chunk；不必紧跟 Index）；
       *   ArgMaxV2（mainEnd）出现即断链：主模型止 / 一次投机推理止。 */
      qwen: {
        gemma:   { kind: 'contains', value: 'GemmaRmsNorm' },
        addNorm: { kind: 'contains', value: 'AddRmsNormBias' },
        faHint:  { kind: 'contains', value: 'FusedInferAttentionScore' },
        slotMap: { kind: 'contains', value: '_compute_slot_mapping_kernel' },
        laHints: ['ChunkGatedDelta', 'ChunkGateDelta', 'GatedDelta', 'CausalConv1D', 'CausalConv1d',
                  'Conv1D', 'Conv1d', 'GdnUpdate', 'fused_gdn_gating', 'recompute_w_u_fwd'],
        ffnHints: ['SwiGLU', 'SwiGlu', 'Swiglu', 'QuantMatmul', 'QuantBatchMatmul', 'MatMulV2', 'MatmulCommon'],
        moeHints: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Dispatch', 'Combine']
      },
      /* MiniMax-M3 工具链层结构标记（markers.mm3；Name 子串包含）：
       *   gemma/addNorm/faHint/moeHints 与 Qwen 工具链同源（vllm-ascend 推理引擎
       *   共性算子族），差异在结构语义：
       *   gemma = GemmaRmsNorm —— 连续 2 个（事件流相邻，中间无边界/证据算子）=
       *     FullAttention 层起点（q/k norm 对）；链首 run 长 3 = embedding norm +
       *     q/k 对（需求规则 3/4），层起点取 run 倒数第 2 个。SA 层内 split_qkv
       *     之后的 Gemma 对是 q/k norm（吸收，不作层起）。
       *   addNorm = AddRmsNormBias —— SA 层两半层起点（注意/MoE）；FA 层内的
       *     后注意/后 FFN 残差 norm 不是边界（证据段判别：ANB 到下一边界间含
       *     saHints/moeHints 算子 → SA 半层起点，否则 FA 层内吸收）。
       *   faHint = FusedInferAttentionScore —— FullAttention（GQA）特征（投机段亦有）；
       *   saHints = SparseAttention 层特征（split_qkv_rmsnorm_rope_kernel /
       *     MsaIndexScore / SparseAttentionScore）——方案判别证据（Qwen 链无此类
       *     算子，mm3 方案优先于 qwen）+ FA 层内 ANB 证据段判别；
       *   moeHints = MoE 证据（MoeGatingTopK + vllm-ascend 各版本变体，同 Qwen）。
       *   Partial RoPE（_triton_rope，名称含 rope 字样模糊识别）与 SwiGLU
       *   （ClippedSwiglu / 名称含 Swiglu 字样）为 FA 层窗内特征算子——FA 层为
       *     整层单窗，两者不参与切窗（需求规则 5.2/5.4 的模糊识别仅影响算子分类
       *     配色 typeHints，不做边界）。
       *   ArgMaxV2（mainEnd）= 主采样（实测为连续双 ArgMax：主采样 + 投机验证）
       *   → 断链；其后首个普通 RmsNorm（非 Gemma/ANB 族，MTP 层输入 norm）起 =
       *   一次投机推理前向（单窗 short 不计层，止于下一个 ArgMaxV2；实测 decode
       *   每主 chunk 3 个投机窗 / modelEnd 后 4 个 ArgMaxV2——首个 ArgMax 为投机
       *   验证采样，先于投机窗出现）。 */
      mm3: {
        gemma:   { kind: 'contains', value: 'GemmaRmsNorm' },
        addNorm: { kind: 'contains', value: 'AddRmsNormBias' },
        faHint:  { kind: 'contains', value: 'FusedInferAttentionScore' },
        saHints: ['split_qkv_rmsnorm_rope', 'MsaIndexScore', 'SparseAttentionScore'],
        moeHints: ['MoeGatingTopK', 'MoeTokenUnpermute', 'DispatchFFNCombine', 'MegaMoE', 'Dispatch', 'Combine']
      },
      /* A5-Step 工具链层结构标记（markers.step；Name 子串包含）：
       *   fused：_fused_add_rms_norm_cast_kernel —— 模块边界（层 2 起 Q 的 RmsNorm
       *     与进入 FFN/MoE 共用此融合算子，严格交替注意/后半）；
       *   layerNorm：首层 Q 的 RmsNorm（须排除 fused / AddRmsNorm / Gemma，以免
       *     融合核或别族 norm 当层起）；PP 中段分片无首层 RmsNorm 时以 fused 起链；
       *   rope：_split_qkv_norm_rope_192_kernel —— 方案判别证据（DSA/SFA 共有）；
       *   dsaAttn：FusedInferAttentionScore —— DSA 全注意（与 Qwen FA 同名，无
       *     Gemma/ANB 时不入 qwen 链）；
       *   sfaHints：SFA 注意证据（indexer_qkz / csa_prefill / indexer_logits /
       *     sparse_attn_prefill）；注意窗内出现 → 层型 SFA，与 DSA 互斥；
       *   ffnHints：Dense FFN 激活 _swiglustep_kernel（DSA 后半）；
       *   moeHints：SFA 后半 MoE（MoeGatingTopK / MoeInitRoutingV3 / GroupedMatmul /
       *     MoeTokenUnpermute / MoeFinalizeRouting / DynamicMxQuant）。 */
      step: {
        fused:   { kind: 'contains', value: 'fused_add_rms_norm_cast' },
        rope:    { kind: 'contains', value: 'split_qkv_norm_rope_192' },
        dsaAttn: { kind: 'contains', value: 'FusedInferAttentionScore' },
        sfaAttn: { kind: 'contains', value: 'sparse_attn_prefill' },
        sfaHints: ['indexer_qkz', 'csa_prefill', 'indexer_logits', 'sparse_attn_prefill'],
        ffnHints: ['swiglustep'],
        moeHints: ['MoeGatingTopK', 'MoeInitRoutingV3', 'GroupedMatmul', 'MoeTokenUnpermute',
                   'MoeFinalizeRouting', 'DynamicMxQuant'],
        moeForms: {
          mega:        ['MegaMoE', 'MegaMoe'],
          unpermute:   ['MoeTokenUnpermute', 'MoeFinalizeRouting'],
          dispatchFfn: ['DispatchFFNCombine'],
          dispatch:    ['Dispatch'],
          combine:     ['Combine']
        }
      }
    },
    splitProfile: {
      /* chunkCut — 全局不变量（现有 + 未来新增模型，禁止按模型另开切分路径）：
       *   只按 markers.slotMap（`_compute_slot_mapping_kernel`）切开；无该算子 →
       *   同一 chunk。连续多段（算子被断开成相邻片段，或时间紧挨着）合成一次。
       *   K1/K2 仅作窗间隙统计参考，不再切 chunk。 */
      chunkCut: 'slotMap',
      /* 阶段0 探测校准（probe-report.md 结论段）定稿，勿随意改：
       * K1/K2 — 层窗边界间隙统计参考（不再用作 chunk 切分）。 */
      K1: 2.5,
      K2: 100,
      /* shortWindowFrac — 窗级短窗判定：窗耗时 < 文件众数窗耗时 × 此系数 → 「采样/投机解码窗」
       *   （不计入模型层数）。实测 pp3 短窗 0.37–0.70ms vs 大窗 ≥3.6ms，比值 >5×。 */
      shortWindowFrac: 0.3,
      /* samplingPassFrac — chunk 级兜底：chunk 总耗时 < 中位 chunk 总耗时 × 此系数 → 整个 chunk 采样 chunk
       *   （个别采样窗可超过窗级阈值，chunk 级修正）。cc192 pp3：chunk 100-160ms vs 采样 chunk 3-4ms。
       *   Decode 主模型 chunk 耗时 ≪ Prefill，但层窗数与 Prefill 同量级 → 不得当采样。 */
      samplingPassFrac: 0.5,
      /* phaseDurRatio — Prefill/Decode 时长兜底：主模型 chunk 最长/最短 ≥ 此倍数
       *   （Decode 前处理+主模型+投机明显短于 Prefill）→ 短侧 Decode、未标注长侧 Prefill。 */
      phaseDurRatio: 5,
      /* decodeShapeDimMax — Decode 算子 Input Shapes 第一维上限（token 维，三族共用）。
       *   主模型段中位数 ≤ 此值 → Decode；同文件大/小维差 ≥8× 时短侧 Decode。 */
      decodeShapeDimMax: 16,
      /* ppStages — PP 前缀分片匹配的级数候选（dataset.ppPrefixMatch）：单卡 whole
       *   实测层数 L ∈ [floor(layers/s), ceil(layers/s)] 且单位形态为该模型前 L 层
       *   → 命中整模型（s 取首个命中级数，记录推断 PP≥s）。覆盖 1/2、1/3、1/4、
       *   1/6、1/8、1/16（需求指定 1/2、1/4、1/8；3 = cc192 DeepSeek 实测；
       *   6/16 覆盖更深切分，形态/链族门控防误报）。 */
      ppStages: [2, 3, 4, 6, 8, 16],
      /* ppSlack — PP 前缀分片的层数容差：均分区间两侧各放宽此层数。vLLM 除均分外
       *   还有按层型配载的不均切分（实测 MiniMax-M3 PP2 = 28+32 ≠ 30+30，FA 全注意
       *   力层重于 SA 稀疏层）；链族 + 前缀形态双重门控下小容差不引入跨族误报。 */
      ppSlack: 2,
      /* 模型层匹配：整模型一个 chunk 的层窗对数、或分卡 Σ_s(各 stage chunk 的层窗对数) == 模型层数 → exact；
       * 也接受一个 chunk 恰为 layers 个层窗（单窗=整层形态）。与层数不符 → unknown 实测 N 层；
       * chunk 间漂移 → weak。层区间按连续切分假设重建（pp0→1..n1, pp1→n1+1..n2, …）。 */
      altClusterFactor: 2,
      exactTime: false
    },
    /* chunk 相位（Prefill/Decode）判定（每份导入的主模型 chunk 必须落到其一）：
     *   1) 算子名证据（phaseHints）：prefill 命中 → 'prefill'（chunked prefill 可混
     *      decode 算子，取 prefill 优先）；否则 decode 证据 → 'decode'。
     *   2) `_compute_slot_mapping_kernel` = 下一 Prefill chunk 或 Decode 起点。
     *      Prefill/Decode 含主模型 + 投机推理，投机不单独成组。
     *   3) Input Shapes 序列维（各操作数第一维取最大）：Decode 通常很小
     *      （≤ decodeShapeDimMax）；明显更大 → 锁 Prefill。同文件大/小维差明显时短侧 Decode。
     *   4) 时长兜底：只填尚未标注的 chunk；用中位数抗异常长尾（某一个 Prefill
     *      卡住变很长时，其余不得改成 Decode）。
     *   5) 仍未标：相对中位时长明显更短 → Decode；其余默认 Prefill。
     *      采样/MTP 不标。界面上方始终画 Prefill/Decode 方块。
     * Qwen3.5 实测（35B, 20260903）：prefill chunk = GDN 分块扫描 ChunkGatedDeltaRule+
     * ChunkFwdO（每 LA 层各 1，时长 300-850ms）；decode chunk = RecurrentGatedDeltaRule
     * （每 LA 层 1，11-45ms）；混合 chunk（chunked prefill 携带 decode token）两者并存。
     * GLM5.1 实测（A3 双机 Prefill-PP4DP1TP8, 20260610）：prefill chunk = DSA 稀疏注意
     * SparseFlashAttention + LightningIndexer（每层各 1）；纯 Prefill 压测（25 chunk =
     * 25 个 chunk），decode 证据未实测。
     * DeepSeek-V4 实测（P-3.5K_1.5K-cc192, 20260825）：prefill chunk = SparseAttnSharedkv
     * + VllmQuantLightningIndexer（'LightningIndexer' 子串与 GLM 通吃）；12 chunk 全为
     * prefill chunk（Input Shapes 首维 1094-2024 token、KV 33144 恒定），无 decode chunk。
     * PromptFlashAttention/PagedAttention 为其余工具链常见相位算子（保守兜底）。
     * GLM/DeepSeek 的 decode 注意算子名待含 decode chunk 的实测补充（若 decode 复用同名
     * 稀疏注意算子，prefill 优先规则会将其归为 prefill——届时按实测修订此处）。 */
    phaseHints: {
      prefill: ['ChunkGatedDeltaRule', 'ChunkFwdO', 'PromptFlashAttention',
                'SparseFlashAttention', 'SparseAttnSharedkv', 'LightningIndexer',
                'sparse_attn_prefill'],
      decode: ['RecurrentGatedDeltaRule', 'PagedAttention']
    },
    headers: {
      /* kernel_details.csv 目标列别名（按 exact→fuzzy 优先级查找） */
      kernel: {
        name:   { exact: ['Name'] },
        type:   { exact: ['Type'] },
        core:   { exact: ['Accelerator Core'], fuzzy: 'acceleratorcore' },
        stream: { exact: ['Stream ID'], fuzzy: 'stream' },
        start:  { exact: ['Start Time(us)'], fuzzy: 'starttime' },
        dur:    { exact: ['Duration(us)'], fuzzy: 'duration' },
        wait:   { exact: ['Wait Time(us)'], fuzzy: 'waittime' },
        shapes: { exact: ['Input Shapes'], fuzzy: 'inputshapes' }
      }
    },
    utilCols: {
      /* kernel_details.csv 利用率列：key -> {exact 别名列表} */
      byKey: {
        aicore_time:    { exact: ['aicore_time(us)', 'aicore_time'] },
        aic_mac_time:   { exact: ['aic_mac_time(us)', 'aic_mac_time'] },
        aic_mac_ratio:  { exact: ['aic_mac_ratio'] },
        aic_scalar_time:{ exact: ['aic_scalar_time(us)', 'aic_scalar_time'] },
        aic_scalar_ratio:{ exact: ['aic_scalar_ratio'] },
        aic_mte1_time:  { exact: ['aic_mte1_time(us)', 'aic_mte1_time'] },
        aic_mte1_ratio: { exact: ['aic_mte1_ratio'] },
        aic_mte2_time:  { exact: ['aic_mte2_time(us)', 'aic_mte2_time'] },
        aic_mte2_ratio: { exact: ['aic_mte2_ratio'] },
        aic_fixpipe_time:{ exact: ['aic_fixpipe_time(us)', 'aic_fixpipe_time'] },
        aic_fixpipe_ratio:{ exact: ['aic_fixpipe_ratio'] },
        aiv_time:       { exact: ['aiv_time(us)', 'aiv_time'] },
        aiv_vec_time:   { exact: ['aiv_vec_time(us)', 'aiv_vec_time'] },
        aiv_vec_ratio:  { exact: ['aiv_vec_ratio'] },
        aiv_scalar_time:{ exact: ['aiv_scalar_time(us)', 'aiv_scalar_time'] },
        aiv_scalar_ratio:{ exact: ['aiv_scalar_ratio'] },
        aiv_mte2_time:  { exact: ['aiv_mte2_time(us)', 'aiv_mte2_time'] },
        aiv_mte2_ratio: { exact: ['aiv_mte2_ratio'] },
        aiv_mte3_time:  { exact: ['aiv_mte3_time(us)', 'aiv_mte3_time'] },
        aiv_mte3_ratio: { exact: ['aiv_mte3_ratio'] }
      },
      /* 需求 3.2 表格列模型（列顺序按需求原文，重复出现的 aic_mac_time(us) 已去重一次，
       * 见 README）：kind time→SUM 聚合、ratio→时长加权平均 */
      tableCols: [
        { key: 'name',   label: 'Name',            agg: 'group' },
        { key: 'shapes', label: 'Input Shapes',    agg: 'group' },
        { key: 'count',  label: 'Count',           agg: 'group' },
        { key: 'durTotal',  label: 'Duration(us)(总)', agg: 'group' },
        { key: 'durAvg',    label: 'Duration(us)(平均)', agg: 'group' },
        { key: 'aic_mac_time',   label: 'aic_mac_time(us)',  kind: 'time' },
        { key: 'aiv_time',       label: 'aiv_time(us)',      kind: 'time' },
        { key: 'aic_mac_ratio',  label: 'aic_mac_ratio',  kind: 'ratio' },
        { key: 'aic_scalar_ratio', label: 'aic_scalar_ratio', kind: 'ratio' },
        { key: 'aic_mte1_ratio', label: 'aic_mte1_ratio', kind: 'ratio' },
        { key: 'aic_mte2_ratio', label: 'aic_mte2_ratio', kind: 'ratio' },
        { key: 'aic_fixpipe_ratio', label: 'aic_fixpipe_ratio', kind: 'ratio' },
        { key: 'aiv_vec_ratio',  label: 'aiv_vec_ratio',  kind: 'ratio' },
        { key: 'aiv_scalar_ratio', label: 'aiv_scalar_ratio', kind: 'ratio' },
        { key: 'aiv_mte2_ratio', label: 'aiv_mte2_ratio', kind: 'ratio' },
        { key: 'aiv_mte3_ratio', label: 'aiv_mte3_ratio', kind: 'ratio' },
        { key: 'aic_scalar_time', label: 'aic_scalar_time(us)', kind: 'time' },
        { key: 'aic_mte1_time', label: 'aic_mte1_time(us)', kind: 'time' },
        { key: 'aic_mte2_time', label: 'aic_mte2_time(us)', kind: 'time' },
        { key: 'aic_fixpipe_time', label: 'aic_fixpipe_time(us)', kind: 'time' },
        { key: 'aiv_vec_time', label: 'aiv_vec_time(us)', kind: 'time' },
        { key: 'aiv_scalar_time', label: 'aiv_scalar_time(us)', kind: 'time' },
        { key: 'aiv_mte2_time', label: 'aiv_mte2_time(us)', kind: 'time' },
        { key: 'aiv_mte3_time', label: 'aiv_mte3_time(us)', kind: 'time' }
      ],
      /* 该组 key 是否「时间」（SUM）还是「比值」（时长加权平均） */
      kindOf: function (key) { /* 由下方闭包填充 */ }
    },
    ui: {
      maxShapeLen: 300
    }
  };

  // utilCols.kindOf 闭包
  (function () {
    var map = {};
    var cols = PA_SEMANTICS.utilCols.tableCols;
    for (var i = 0; i < cols.length; i++) if (cols[i].kind) map[cols[i].key] = cols[i].kind;
    PA_SEMANTICS.utilCols.kindOf = function (key) { return map[key] || null; };
  })();

  /* ---------------- 展开层表 ----------------
   * expandModel(m) → layerSpec[0..layers]，下标 1..layers = {no,type} */
  function expandModel(m) {
    var spec = [null];
    var no = 0;
    for (var bi = 0; bi < m.blocks.length; bi++) {
      var b = m.blocks[bi];
      for (var r = 0; r < b.repeat; r++) {
        var parts = b.parts;
        for (var pi = 0; pi < parts.length; pi++) {
          var type = parts[pi][0];
          var cnt = parts[pi][1];
          for (var c = 0; c < cnt; c++) { no++; spec.push({ no: no, type: type }); }
        }
      }
    }
    spec.layers = no;
    return spec;
  }

  /* 预展开 + 块边界（Flash: [0,2,42,43]；Pro: [0,2,60,61]）+ 单位形态表
   * _unitKinds：声明 singleTypes 的模型（如 GLM5.1 = 3 单窗 Dense + 75 对窗 DSA）
   * 逐层给出 'single'|'pair'；声明 unitForm:'pair' 的模型（Qwen3.5 系列 / GLM5.2 / A5-Step，
   * 每层恒注意+FFN/MoE 对窗）给出全 'pair'；供 dataset.matchModel 形态校验；未声明者保持
   * null（仅按层数匹配，兼容整模型单窗/对窗两种实测形态）。 */
  for (var i = 0; i < PA_MODELS.length; i++) {
    var m = PA_MODELS[i];
    m._expanded = expandModel(m);
    var acc = [0], cur = 0;
    for (var j = 0; j < m.blocks.length; j++) {
      cur += m.blocks[j].repeat * m.blocks[j].parts.reduce(function (s, p) { return s + p[1]; }, 0);
      acc.push(cur);
    }
    m.blockBoundaries = acc;
    m._unitKinds = null;
    if (m.singleTypes && m.singleTypes.length) {
      var uk = [];
      for (var L = 1; L <= m._expanded.layers; L++) {
        uk.push(m.singleTypes.indexOf(m._expanded[L].type) >= 0 ? 'single' : 'pair');
      }
      m._unitKinds = uk;
    } else if (m.unitForm === 'pair') {
      var uk2 = [];
      for (var L2 = 1; L2 <= m._expanded.layers; L2++) uk2.push('pair');
      m._unitKinds = uk2;
    }
  }

  root.PA = root.PA || {};
  root.PA_MODELS = PA_MODELS;
  root.PA_SEMANTICS = PA_SEMANTICS;
  root.PA.models = { MODELS: PA_MODELS, SEMANTICS: PA_SEMANTICS, expandModel: expandModel };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { MODELS: PA_MODELS, SEMANTICS: PA_SEMANTICS, expandModel: expandModel };
  }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this);
