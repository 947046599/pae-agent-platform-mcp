/* DeepSeek-V4.1-Flash on vllm-ascend（AscendDeepseekV41ForCausalLM，model_type=deepseek_v41）。
 * 对照 ModelScope Eco-Tech/DeepSeek-V4.1-Flash-w8a8 的 text_config：
 *   40 层，D=5120，384 专家，q_lora=1280，index_n_heads=32。
 * compress_ratios：0=SWA，2=C2A（ratio-2 环压缩），1=C1A（ratio-1 压缩）。
 *   L1–L2 SWA；L3–L20 C2A；L21–L40 C1A。checkpoint 多 3 条 MTP/DSpark ratio。
 * KV 源层 [2,8,14,20] 才写 compressor；Index 源层才跑 QLI v3；其余复用共享 cache / topk。
 * 未给 num_hash_layers，运行时默认 0，全部 routed MoE。
 * 卡片 shape 只写常量、核固定维和计算公式（T/B/H_q/N_blk 等由用户对照自己的切分与 profiling 代入）。
 * profiling Name 以 算子结构数据/deepseek_v4.1算子与shape清单 为准；decode 路径的别名排在后面。
 * 每层：npu_hc_pre_v3 → input_layernorm → dsa_v41_forward → npu_hc_post
 *       → npu_hc_pre_v3 → npu_rms_norm_cast → MoE → npu_hc_post。
 * 末层 hc_collapse 收流。L2 / L15 进层前走 Engram。
 */
(function (root) {
  var MODEL = 'vllm_ascend/models/deepseek_v41/model.py';
  var DSA = 'vllm_ascend/attention/dsa_v41.py';
  var OPS_DSA = 'vllm_ascend/ops/dsa.py';
  var IDX = 'vllm_ascend/models/deepseek_v41/indexer.py';
  var CMP = 'vllm_ascend/models/deepseek_v41/compressor.py';
  var PLAN = 'vllm_ascend/attention/dsa_v41.py';
  var DEV = 'vllm_ascend/device/device_op.py';
  var W8 = 'vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py';
  var LN = 'vllm_ascend/ops/layernorm.py';
  var ROUTER = 'vllm_ascend/ops/fused_moe/router/fused_topk_router.py';
  var COMM = 'vllm_ascend/ops/fused_moe/moe_comm_method.py';
  var EXP = 'vllm_ascend/ops/fused_moe/routed_experts.py';
  var MMLP = 'vllm_ascend/ops/fused_moe/moe_mlp.py';
  var DISP = 'vllm_ascend/ops/fused_moe/token_dispatcher.py';
  var VEMB = 'vllm_ascend/ops/vocab_parallel_embedding.py';
  var RUN = 'vllm_ascend/worker/model_runner_v1.py';
  var SAMP = 'vllm_ascend/sample/sampler.py';

  function node(id, kind, name, shape, file, symbol, detail, col, row) {
    return {
      id: id,
      kind: kind,
      name: name,
      shape: shape,
      file: file,
      symbol: symbol,
      detail: detail,
      col: col,
      row: row
    };
  }

  function attachInner(list, id, inner) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) list[i].inner = inner;
  }

  // profile 是 kernel_details.csv 的 Name。同一功能有多个接口时写成数组。
  // 清单（prefill）：WeightNz / SparseFlashMla / QuantLightningIndexerV2 / TBMM / DynamicQuant。
  var PROF_QMM = [
    'aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3',
    'aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3'
  ];
  var PROF_MM = [
    'aclnnMatmul_MatMulCommon_MatMulV2',
    'aclnnMatmul_MatMulV3Common_MatMulV3'
  ];
  var PROF_MM_V3 = [
    'aclnnMatmul_MatMulV3Common_MatMulV3',
    'aclnnMatmul_MatMulCommon_MatMulV2'
  ];
  var PROF_TBMM = [
    'aclnnTransposeBatchMatMul_TransposeBatchMatMul_TransposeBatchMatMul',
    'aclnnTransposeQuantBatchMatMul_TransposeQuantBatchMatMul_TransposeQuantBatchMatMul'
  ];
  var PROF_DQ = [
    'aclnnDynamicQuantV2_DynamicQuant_DynamicQuant',
    'DynamicMxQuant'
  ];
  var PROF_SFA = ['SparseFlashMla', 'mixed_quant_sparse_flash_mla'];
  var PROF_LI = ['QuantLightningIndexerV2', 'QuantLightningIndexer'];
  function setProfile(list, id, profile) {
    if (!list) return;
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === id && (list[i].kind === 'op' || list[i].kind === 'fusion')) list[i].profile = profile;
    }
  }
  function profileMla(nodes) {
    setProfile(nodes, 'qa', PROF_QMM);
    setProfile(nodes, 'qb', PROF_QMM);
    setProfile(nodes, 'kvm', PROF_QMM);
    setProfile(nodes, 'ob', PROF_QMM);
    setProfile(nodes, 'qn', ['RmsNorm'].concat(PROF_DQ));
    setProfile(nodes, 'kvn', ['RmsNorm']);
    setProfile(nodes, 'qrope', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'kvr', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'orope', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'oa', PROF_TBMM);
    setProfile(nodes, 'sfa', PROF_SFA);
  }
  function profileMoe(nodes, hash) {
    setProfile(nodes, 'glinear', PROF_MM);
    setProfile(nodes, 'topk', hash ? ['MoeGatingTopKHash'] : ['MoeGatingTopKHash']);
    setProfile(nodes, 'fuse', ['DispatchFFNCombine']);
  }
  function profileBookends(mods) {
    setProfile(mods.resid.nodes, 'nin', ['RmsNorm']);
    setProfile(mods.resid.nodes, 'npost', ['RmsNormCast']);
    setProfile(mods.embed.nodes, 'idx', ['aclnnIndex_IndexAiCore_Index']);
    setProfile(mods.embed.nodes, 'ge', ['aclnnGeScalar_GreaterEqual_GreaterEqual']);
    setProfile(mods.embed.nodes, 'lt', ['aclnnLtScalar_LessAiCore_Less']);
    setProfile(mods.embed.nodes, 'land', ['aclnnBitwiseAndTensor_LogicalAndAiCore_LogicalAnd']);
    setProfile(mods.embed.nodes, 'sub', ['aclnnSub_SubAiCore_Sub', 'aclnnSubs_SubAiCore_Sub']);
    setProfile(mods.embed.nodes, 'mul', ['aclnnMul_MulAiCore_Mul', 'aclnnMuls_MulAiCore_Mul']);
    setProfile(mods.embed.nodes, 'emb', ['aclnnEmbedding_GatherV2AiCore_GatherV2']);
    setProfile(mods.fnorm.nodes, 'nn', ['RmsNorm']);
    setProfile(mods.lmhead.nodes, 'lg', PROF_MM);
  }

  /* 算子卡片只写输入 shape；多输入用 ; 分隔。 */
  function io(ins, outs) {
    return ins;
  }

  var INSIDE = '这一步收在外面的融合核里，未融合时单独是这个算子。';

  var VARIANTS = [
    {
      id: 'deepseek_v41_flash',
      label: 'DeepSeek-V4.1-Flash',
      D: 5120,
      q_lora: 1280,
      heads: 64,
      o_groups: 8,
      I: 2304,
      E: 384,
      index_topk: 512,
      index_n_heads: 32,
      rsf: 1.5,
      numLayers: 40,
      numHashLayers: 0,
      compressRatios: [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
      kvSources: [2, 8, 14, 20],
      indexSources: [2, 8, 14, 20, 24, 28, 32, 36],
      candidateSource: 20,
      engramLayers: [1, 14]
    }
  ];

  function buildGraph(V) {

  /* —— mHC —— model.py：npu_hc_pre_v3 / npu_hc_post。融合单核；点开看内部逻辑步骤。 */
  var hcPreInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '入核多流 residual。', 0, 0),
      node('flat', 'op', 'flatten', io('[T, hc, D]', '[T, hc×D]'), MODEL, 'hc_pre', INSIDE + 'flatten(2) 成 [T, hc×D]，再 float。', 0, 1),
      node('xf', 'tensor', 'x_flat', '[T, hc×D]', MODEL, 'hc_pre', '', 0, 2),
      node('rms', 'op', 'inv_rms', io('[T, hc×D]', '[T, kd]'), MODEL, 'hc_pre', INSIDE + 'rsqrt(mean(x²)+norm_eps)；对照官方 torch.rsqrt。', 0, 3),
      node('rstd', 'tensor', 'rsqrt', '[T, kd]', MODEL, 'hc_pre', '', 0, 4),
      node('wfn', 'weight', 'hc_fn', '[hc×D → mix_hc]', MODEL, 'hc_attn_fn / hc_ffn_fn', '参数 [mix_hc, hc×D]。', 1, 5),
      node('lin', 'op', 'F.linear', io('[T, hc×D]; [mix_hc, hc×D]', '[T, mix_hc]'), MODEL, 'hc_pre', INSIDE + 'mixes = linear(x_flat, hc_fn) * rsqrt。', 0, 5),
      node('mix', 'tensor', 'mixes', '[T, mix_hc]', MODEL, 'hc_pre', '', 0, 6),
      node('wsc', 'weight', 'hc_scale', '[→ hc_parts]', MODEL, 'hc_attn_scale / hc_ffn_scale', '长度 3；Sinkhorn 三路。', 1, 6),
      node('wbase', 'weight', 'hc_base', '[→ mix_hc]', MODEL, 'hc_attn_base / hc_ffn_base', '长度 24；Sinkhorn 迭代 hc_sinkhorn_iters=20。', 2, 6),
      node('pin', 'tensor', 'pre_mix_in', '[T, hc]', MODEL, 'hc_pre', '核第 5 路输入。', 2, 7),
      node('sk', 'op', 'hc_split_sinkhorn', io('[T, mix_hc]; [hc_parts]; [mix_hc]; [T, hc]', '[T, hc]; [T, hc]; [T, hc, hc]'), MODEL, 'hc_split_sinkhorn', INSIDE + '拆出 pre / post / comb 三路；对照官方 kernel.hc_split_sinkhorn。', 0, 7),
      node('prew', 'tensor', 'pre', '[T, hc]', MODEL, 'hc_pre', '本步加权系数。', 0, 8),
      node('post', 'tensor', 'post', '[T, hc]', MODEL, 'hc_pre', '留给 npu_hc_post。', 1, 8),
      node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'hc_pre', '留给 npu_hc_post。', 2, 8),
      node('sum', 'op', 'weighted sum', io('[T, hc, D]; [T, hc]', '[T, D]'), MODEL, 'hc_pre', INSIDE + 'y = Σ_hc (pre · x)；收成单流。', 0, 9),
      node('y', 'tensor', 'hidden_states', '[T, D]', MODEL, 'hc_pre', '单流出核。', 0, 10)
    ],
    edges: [
      ['h', 'flat'], ['flat', 'xf'], ['xf', 'rms'], ['rms', 'rstd'], ['rstd', 'lin'],
      ['xf', 'lin', 'skirt', 'right'], ['wfn', 'lin', 'left'], ['lin', 'mix'],
      ['mix', 'sk', 'down', 'src'], ['wsc', 'sk'], ['wbase', 'sk'], ['pin', 'sk', 'left'],
      ['sk', 'prew'], ['sk', 'post'], ['sk', 'comb'],
      ['h', 'sum', 'skirt', 'out'], ['prew', 'sum'], ['sum', 'y']
    ]
  };
  var hcPreNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV41DecoderLayer.forward', '多流 residual；hc_mult=4。', 0, 0),
    node('w', 'weight', 'hc_fn / scale / base', '[mix_hc, hc×D]', MODEL, 'hc_attn_fn / hc_ffn_fn', '另含 hc_scale[hc_parts]、hc_base[mix_hc]。', 1, 0),
    node('pin', 'tensor', 'pre_mix', '[T, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', 'HcPre 第 5 输入。', 2, 0),
    node('pre', 'fusion', 'npu_hc_pre_v3', io('[T, hc, D]; [mix_hc, hc×D]; [hc_parts]; [mix_hc]; [T, hc]', '[T, D]; [T, hc]; [T, hc, hc]; [T, hc]'), MODEL, 'torch.ops._C_ascend.npu_hc_pre_v3', '融合单核。五输入四输出：hidden / post / comb / pre_mix。点开看内部。', 0, 1),
    node('y', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '单流，再进 layernorm / attn / MoE。', 0, 2),
    node('post', 'tensor', 'post', '[T, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '给 npu_hc_post。', 1, 2),
    node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '给 npu_hc_post。', 2, 2),
    node('pout', 'tensor', 'pre_mix', '[T, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '第 4 路输出，末层 hc_collapse 用。', 3, 2)
  ];
  var hcPreEdges = [
    ['h', 'pre'], ['w', 'pre'], ['pin', 'pre'], ['pre', 'y'], ['pre', 'post'], ['pre', 'comb'], ['pre', 'pout']
  ];
  attachInner(hcPreNodes, 'pre', hcPreInner);
  setProfile(hcPreNodes, 'pre', ['HcPre']);
  setProfile(hcPreInner.nodes, 'rms', ['HcPreInvRms']);
  setProfile(hcPreInner.nodes, 'lin', PROF_MM_V3);
  setProfile(hcPreInner.nodes, 'sk', ['HcPreSinkhorn']);

  var hcPostNodes = [
    node('x', 'tensor', 'branch_out', '[T, D]', MODEL, 'DeepseekV41DecoderLayer.hc_post', '调用前 unsqueeze 成 [B_npu, T, D]。', 0, 0),
    node('res', 'tensor', 'residual', '[T, hc, D]', MODEL, 'DeepseekV41DecoderLayer.forward', 'unsqueeze → [B_npu, T, hc, D]。', 1, 0),
    node('post', 'tensor', 'post', '[T, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', 'unsqueeze → [B_npu, T, hc]。', 2, 0),
    node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', 'unsqueeze → [B_npu, T, hc, hc]。', 3, 0),
    node('op', 'op', 'npu_hc_post', io('[B_npu, T, D]; [B_npu, T, hc, D]; [B_npu, T, hc]; [B_npu, T, hc, hc]', '[B_npu, T, hc, D]'), MODEL, 'torch.ops._C_ascend.npu_hc_post', '调用前 unsqueeze 成 B_npu=1，返回再 squeeze 成 [T, hc, D]。', 1, 1),
    node('out', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV41DecoderLayer.hc_post', '多流，交给下一半层或下一层。', 1, 2)
  ];
  var hcPostEdges = [
    ['x', 'op'], ['res', 'op'], ['post', 'op'], ['comb', 'op'], ['op', 'out']
  ];
  setProfile(hcPostNodes, 'op', ['HcPost']);

  /* —— MLA / SWA prolog —— */
  function mlaNodes(prefixDetail) {
    return [
      node('h', 'tensor', 'hidden_states', '[T, D]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'hc_pre + input_layernorm 之后。' + (prefixDetail || ''), 0, 0),
      node('wa', 'weight', 'wq_a', '[D → q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'q_lora=' + V.q_lora + '。Ascend W8A8 物理布局可为 NZ。', 1, 0),
      node('qa', 'op', 'npu_quant_matmul', io('[T, D]; [q_lora, D]', '[T, q_lora]'), W8, 'torch_npu.npu_quant_matmul', '逻辑权重 [q_lora, D]；量化路径前序 npu_dynamic_quant。', 0, 1),
      node('qat', 'tensor', 'q_a', '[T, q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', '', 0, 2),
      node('qn', 'op', 'npu_rms_norm_dynamic_quant', io('[T, q_lora]; [q_lora]', '[T, q_lora]; [T]'), DSA, 'torch.ops._C_ascend.npu_rms_norm_dynamic_quant', 'prefill 清单拆成 RmsNorm + DynamicQuant；decode 才是 DynamicMxQuant。', 0, 3),
      node('wb', 'weight', 'wq_b', '[q_lora → H_q × d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'd_h=512；H_q=' + V.heads + '/TP。', 1, 3),
      node('qb', 'op', 'npu_quant_matmul', io('[T, q_lora]; [nz0, nz1, nz_r, nz_c]; [H_q×d_h]; [T]', '[T, H_q × d_h]'), W8, 'torch_npu.npu_quant_matmul', '再 unflatten 成 [T, H_q, d_h]。NZ 四维见 nz0/nz1/nz_r/nz_c。', 0, 4),
      node('qrope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_q, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_q, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'q.unsqueeze(1)；只转 rope 段 d_rot。', 0, 5),
      node('q', 'tensor', 'q', '[T, H_q, d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', '', 0, 7),
      node('wkv', 'weight', 'wkv', '[D → d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'DSA KV 潜变量宽度=d_h=512（MQA）。', 1, 1),
      node('kvm', 'op', 'npu_quant_matmul', io('[T, D]; [d_h, D]', '[T, d_h]'), W8, 'torch_npu.npu_quant_matmul', 'KV 潜变量投影，宽 d_h。', 1, 2),
      node('kvn', 'op', 'npu_rms_norm', io('[T, d_h]; [d_h]', '[T, d_h]'), LN, 'AscendRMSNorm', 'kv_norm。', 1, 3),
      node('kvr', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_kv, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_kv, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'H_kv=1（MQA）。', 1, 4),
      node('swa', 'cache', 'swa kv cache', io('[N_blk, B_swa, d_h]; [T, slot]; [T, d_h]', '[N_blk, B_swa, d_h]'), DSA, 'AscendDSAImpl._write_kv_cache', 'ScatterNdUpdateSk 三维页；SFA 读时扩成 [N_blk, B_swa, H_kv, d_h]。', 1, 5),
      node('qr', 'tensor', 'qr', '[T, q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'q_a 归一化后，Indexer wq_b 吃它。', 2, 3)
    ];
  }
  var mlaEdges = [
    ['h', 'qa'], ['wa', 'qa'], ['qa', 'qat'], ['qat', 'qn'], ['qn', 'qb'], ['wb', 'qb'],
    ['qb', 'qrope'], ['qrope', 'q'],
    ['h', 'kvm'], ['wkv', 'kvm'], ['kvm', 'kvn'], ['kvn', 'kvr'], ['kvr', 'swa'],
    ['qn', 'qr']
  ];

  var oProjTail = [
    node('ao', 'tensor', 'attn_out', '[T, H_q, d_h]', DSA, 'AscendDSAImpl._forward_attention', 'npu_sparse_flash_mla 输出（MQA）。', 0, 0),
    node('orope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_q, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_q, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'o 侧 inverse partial RoPE（可 negate_sin）。', 0, 1),
    node('woa', 'weight', 'wo_a', '[H_q×d_h/n_g → o_lora]×n_g', DSA, 'AscendDSAImpl._wo_a_bmm', '加载后 view 成 [n_g, H_q×d_h/n_g, o_lora]；n_g=o_groups/TP，o_lora=1024。', 1, 2),
    node('oa', 'op', 'npu_transpose_quant_batchmatmul', io('[T, n_g, g_h]; [n_g, g_h, o_lora]', '[T, n_g, o_lora]'), DSA, 'torch_npu.npu_transpose_quant_batchmatmul', 'prefill 清单是 TransposeBatchMatMul；decode 才是 TransposeQuantBatchMatMul。', 0, 2),
    node('wob', 'weight', 'wo_b', '[n_g × o_lora → D]', DSA, 'AscendDSAImpl._forward_o_proj', 'RowParallel O up_proj。', 1, 3),
    node('ob', 'op', 'npu_quant_matmul', io('[T, n_g×o_lora]; [D, n_g×o_lora]', '[T, D]'), W8, 'torch_npu.npu_quant_matmul', 'wo_b；输入来自 oa 的 reshape。', 0, 3),
    node('out', 'tensor', 'hidden_states', '[T, D]', OPS_DSA, 'AscendDeepseekSparseAttention.forward', '回给 npu_hc_post。', 0, 4)
  ];
  var oProjEdges = [
    ['ao', 'orope'], ['orope', 'oa'], ['woa', 'oa'], ['oa', 'ob'], ['wob', 'ob'], ['ob', 'out']
  ];

  /* —— C2 环压缩（ratio=2：FP32 wkv/wgate + pool_projected） —— */
  var compressorInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, D]', CMP, 'DeepseekV41Compressor.forward', 'KV 源层才构造 compressor。', 0, 0),
      node('wkv', 'weight', 'wkv', '[D → d_h]', CMP, 'DeepseekV41Compressor.wkv', 'ratio=2 时 FP32 Linear。', 1, 0),
      node('wgate', 'weight', 'wgate', '[D → d_h]', CMP, 'DeepseekV41Compressor.wgate', '仅 C2A。', 2, 0),
      node('proj', 'op', 'F.linear wkv/wgate', io('[T, D]; [d_h, D]; [d_h, D]', '[T, d_h]; [T, d_h]'), CMP, 'DeepseekV41Compressor.pool_projected', INSIDE + 'hidden.float() 后两路投影。', 0, 1),
      node('state', 'cache', 'state_cache', '[N_blk, B_cmp, H_kv, 2×d_h]', CMP, 'DeepseekV41Compressor.state_cache', '环压缩状态；head_size=2×d_h。页宽 B_cmp=B_swa/cmp_ratio。', 2, 1),
      node('pool', 'op', 'compressor_from_projected', io('[T, d_h]; [T, d_h]; [N_blk, B_cmp, 2×d_h]', '[T, d_h]'), CMP, 'compressor_triton.compressor_from_projected', INSIDE + 'C2 ring pool，再 RMSNorm。', 0, 2),
      node('kv', 'tensor', 'compressed_kv', '[T, d_h]', CMP, 'DeepseekV41Compressor.pool_projected', 'RoPE 后写入 long_kv / indexer K。', 0, 3)
    ],
    edges: [
      ['h', 'proj', 'down', 'src'], ['wkv', 'proj'], ['wgate', 'proj'],
      ['proj', 'pool'], ['state', 'pool'], ['pool', 'kv']
    ]
  };

  /* —— C1 压缩（ratio=1：BF16 wkv + RMSNorm，无 ring） —— */
  var compressorC1Inner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, D]', CMP, 'DeepseekV41Compressor.forward', 'ratio=1：无 wgate、无 state_cache。', 0, 0),
      node('wkv', 'weight', 'wkv', '[D → d_h]', CMP, 'DeepseekV41Compressor.wkv', 'BF16 Linear。', 1, 0),
      node('proj', 'op', 'F.linear', io('[T, D]; [d_h, D]', '[T, d_h]'), CMP, 'DeepseekV41Compressor.forward', INSIDE + 'self.wkv(x)。', 0, 1),
      node('kvn', 'op', 'npu_rms_norm', io('[T, d_h]; [d_h]', '[T, d_h]'), LN, 'DeepseekV41Compressor.norm', INSIDE + 'self.norm(wkv(x))。', 0, 2),
      node('kv', 'tensor', 'compressed_kv', '[T, d_h]', CMP, 'DeepseekV41Compressor.forward', 'RoPE 后写入 compressed KV。', 0, 3)
    ],
    edges: [
      ['h', 'proj'], ['wkv', 'proj'], ['proj', 'kvn'], ['kvn', 'kv']
    ]
  };
  setProfile(compressorInner.nodes, 'proj', PROF_MM);
  setProfile(compressorInner.nodes, 'pool', ['_pool_kernel', '_cache_update_kernel']);
  setProfile(compressorC1Inner.nodes, 'proj', PROF_MM);
  setProfile(compressorC1Inner.nodes, 'kvn', ['RmsNorm']);

  /* —— Index 源层 QLI v3（无 Hadamard、无 Indexer 侧 compressor） —— */
  var liNodes = [
    node('qr', 'tensor', 'qr', '[T, q_lora]', DSA, 'AscendDSAV41Impl._preprocess', 'q_a 经 q_norm 后给 indexer.wq_b。', 0, 0),
    node('wq', 'weight', 'indexer.wq_b', '[q_lora → H_idx × d_idx]', IDX, 'DeepseekV41Indexer.project_query', 'H_idx=32，d_idx=128。', 1, 0),
    node('qli', 'op', 'npu_quant_matmul', io('[T, q_lora]; [nz0, nz1, nz_r, nz_c]; [H_idx×d_idx]; [T]', '[T, H_idx × d_idx]'), IDX, 'torch_npu.npu_quant_matmul', '再 unflatten 成 [T, H_idx, d_idx]。H_idx 不随 TP 切。', 0, 1),
    node('qirope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_idx, d_idx]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_idx, d_idx]'), IDX, 'DeepseekV41Indexer.apply_query_rope', 'partial rope 覆盖 index 头末 d_rot。', 0, 2),
    node('qi', 'tensor', 'q_indexer', '[T, H_idx, d_idx]', IDX, 'DeepseekV41Indexer.quantize_query', '量化后进 QLI。', 0, 3),
    node('kcache', 'cache', 'indexer k/scale cache', io('[N_blk, B_cmp, d_idx]; [T, slot]; [T, d_idx]', '[N_blk, B_cmp, d_idx]; [N_blk, B_cmp, kd]'), IDX, 'DeepseekV41Indexer.update_keys', 'Scatter 三维页；QLI 读 [N_blk, B_cmp, H_kv, d_idx]。', 1, 2),
    node('ww', 'weight', 'weights_proj', '[D → H_idx]', IDX, 'DeepseekV41Indexer.project_weights', '', 2, 1),
    node('wts', 'op', 'F.linear', io('[T, D]; [H_idx, D]', '[T, H_idx]'), IDX, 'DeepseekV41Indexer.project_weights', '再 × softmax_scale × H_idx^-0.5。', 2, 2),
    node('li', 'op', 'npu_quant_lightning_indexer_v3', io('[T, H_idx, d_idx]; [N_blk, B_cmp, H_kv, d_idx]; [T, H_idx]; [T, H_idx]; [N_blk, B_cmp, H_kv]; [B1]; []; []; [B]; [B]; [B, m_bl]; []; [tile]; []', '[T, G_li, topk]'), IDX, 'torch.ops._C_ascend.npu_quant_lightning_indexer_v3', '空槽保持 []，不能把 block_table 提前。candidate_mode：源层=1，过滤层=2，普通 Index 源=3。', 0, 4),
    node('topk', 'tensor', 'topk_indices', '[T, G_li, topk]', IDX, 'DeepseekV41Indexer.select_projected', '写入 shared_state，供后续消费层复用。', 0, 5)
  ];
  var liEdges = [
    ['qr', 'qli'], ['wq', 'qli'], ['qli', 'qirope'], ['qirope', 'qi'],
    ['qi', 'li'], ['kcache', 'li'], ['ww', 'wts'], ['wts', 'li'], ['li', 'topk']
  ];
  setProfile(liNodes, 'qli', PROF_QMM);
  setProfile(liNodes, 'qirope', ['InplacePartialRotaryMul']);
  setProfile(liNodes, 'wts', PROF_MM);
  setProfile(liNodes, 'li', PROF_LI);

  /* —— 注意力：SWA / C2 源 / C2 消费 / C1 源 / C1 Index / C1 消费 —— */
  function buildAttn(kind) {
    var isSrc = kind === 'c2' || kind === 'c1';
    var isCmp = kind === 'c2' || kind === 'c1' || kind === 'c2c' || kind === 'c1i' || kind === 'c1c';
    var notes = {
      swa: ' compress_ratio=0，只写 SWA cache。',
      c2: ' C2A 源层：环压缩写 long KV，并跑 QLI。',
      c2c: ' C2A 消费层：读共享压缩 KV 与 topk，不写 compressor、不跑 QLI。',
      c1: ' C1A KV+Index+candidate 源（L21）：ratio-1 压缩并写出 candidate blocks。',
      c1i: ' C1A Index 源：candidate_mode=2 过滤后再 TopK。',
      c1c: ' C1A 消费层：复用上一个 Index 源的 topk。'
    };
    var nodes = mlaNodes(notes[kind] || '');
    var edges = mlaEdges.slice();
    var rowBase = 7;
    if (isSrc) {
      var cmpDetail = kind === 'c2'
        ? 'C2A：FP32 wkv/wgate + ring pool；cmp_ratio=2。点开内部。'
        : 'C1A：BF16 wkv + RMSNorm；cmp_ratio=1。无 ring state。点开内部。';
      nodes.push(
        node('acmp', 'fusion', 'compressor', io(kind === 'c2' ? '[T, D]; [d_h, D]; [d_h, D]; [N_blk, B_cmp, 2×d_h]' : '[T, D]; [d_h, D]', '[T, d_h]'), CMP, 'DeepseekV41Compressor', cmpDetail, 0, rowBase),
        node('ckv', 'cache', 'compressed kv cache', io('[N_blk, B_cmp, d_h]; [T, slot]; [T, d_h]', '[N_blk, B_cmp, d_h]'), DSA, 'AscendDSAV41Impl._write_compressed_source', 'Scatter 三维页；SFA 读 [N_blk, B_cmp, H_kv, d_h]。', 1, rowBase)
      );
      edges.push(['h', 'acmp'], ['acmp', 'ckv']);
      attachInner(nodes, 'acmp', kind === 'c2' ? compressorInner : compressorC1Inner);
      rowBase += 1;
    } else if (isCmp) {
      nodes.push(
        node('ckv', 'cache', 'compressed kv cache', io('[N_blk, B_cmp, H_kv, d_h]', '[N_blk, B_cmp, H_kv, d_h]'), DSA, 'AscendDSAV41Impl._forward_attention', '读共享压缩 cache；PA_BBND 的 H_kv=1。', 1, rowBase)
      );
      rowBase += 1;
    }
    if (kind === 'c2' || kind === 'c1' || kind === 'c1i') {
      nodes.push(node('topk', 'tensor', 'topk_indices', '[T, G_li, topk]', IDX, 'DeepseekV41Indexer.select_projected', '本层 QLI 写出，供后续消费层复用。', 2, rowBase - 1));
    } else if (kind === 'c2c' || kind === 'c1c') {
      nodes.push(node('topk', 'tensor', 'topk_indices', '[T, G_li, topk]', DSA, 'DeepseekV41SharedAttentionState', '复用 Index 源层写入的 shared_state.topk_indices。', 2, rowBase - 1));
    } else {
      nodes.push(node('topk', 'tensor', 'topk_indices', '—', DSA, 'AscendDSAV41Impl._forward_attention', 'SWA-only：cmp_ratio=0，不传 cmp_kv。', 2, 6));
    }
    /* 18 槽对齐 SparseFlashMla；空槽写 []，不能把后面的表提前。 */
    var sfaIn = kind === 'swa'
      ? '[T, H_q, d_h]; [N_blk, B_swa, H_kv, d_h]; []; []; []; [B, m_bl]; []; [B1]; []; []; []; [B]; []; []; []; []; [H_q]; [tile]'
      : '[T, H_q, d_h]; [N_blk, B_swa, H_kv, d_h]; [N_blk, B_cmp, H_kv, d_h]; []; [T, G_li, topk]; [B, m_bl]; [B, m_bl]; [B1]; []; []; []; [B]; [B]; [B]; []; []; [H_q]; [tile]';
    var ratioNote = kind === 'c2' || kind === 'c2c' ? 'cmp_ratio=2' : kind === 'swa' ? 'cmp_ratio=0' : 'cmp_ratio=1';
    var sfaDetail = kind === 'swa'
      ? '第 3 路空 cmp_kv（cmp_ratio=0），不是 block_table。block_table 在第 6 槽。'
      : '第 4 槽空（sparse 索引占位）；SWA 与压缩各一张 block_table。';
    nodes.push(
      node('sfa', 'op', 'npu_sparse_flash_mla', io(sfaIn, '[T, H_q, d_h]'), PLAN, 'torch.ops._C_ascend.npu_sparse_flash_mla', 'layout_q=TND、layout_kv=PA_BBND。prefill 清单 Name=SparseFlashMla。' + ratioNote + '。' + sfaDetail, 0, rowBase + 1)
    );
    edges.push(['q', 'sfa'], ['swa', 'sfa'], ['topk', 'sfa']);
    if (isCmp) edges.push(['ckv', 'sfa']);
    var aoRow = rowBase + 2;
    oProjTail.forEach(function (n) {
      nodes.push(Object.assign({}, n, { row: aoRow + n.row }));
    });
    edges = edges.concat(oProjEdges);
    edges.push(['sfa', 'ao']);
    return { nodes: nodes, edges: edges };
  }

  var swaPack = buildAttn('swa');
  var c2Pack = buildAttn('c2');
  var c2cPack = buildAttn('c2c');
  var c1Pack = buildAttn('c1');
  var c1iPack = buildAttn('c1i');
  var c1cPack = buildAttn('c1c');
  [swaPack, c2Pack, c2cPack, c1Pack, c1iPack, c1cPack].forEach(function (pack) {
    profileMla(pack.nodes);
  });

  /* —— MoE —— HcPre 后：RmsNorm → gate linear → MoeGatingTopKHash → dispatch_ffn_combine。
   * 专家 GEMM 只在融合核内部。 */
  var moeInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, D]', COMM, 'MoECommMethod.fused_experts', '', 0, 0),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', COMM, 'MoECommMethod.fused_experts', 'top_k=6；schema 名 expert_idx。', 1, 0),
      node('disp', 'op', 'dispatch', io('[T, D]; [T, top_k]; []; []; []; []; []', '[n, D]; [E_loc]'), COMM, 'dispatch_ffn_combine', INSIDE + '按 topk_ids 派发。', 0, 1),
      node('gmm1', 'op', 'npu_grouped_matmul', io('[n, D]; [E_loc, nz0, nz1, nz_r, nz_c]; [E_loc, 2×I]; [n]; [E_loc]', '[n, I]'), EXP, 'torch_npu.npu_grouped_matmul', INSIDE, 0, 2),
      node('swiglu', 'op', 'npu_swiglu_group_quant', io('[n, 2×I]', '[n, I]'), MMLP, 'npu_swiglu_group_quant', INSIDE, 0, 3),
      node('gmm2', 'op', 'npu_grouped_matmul', io('[n, I]; [E_loc, I, D]; []; [E_loc, D]; []; []; []; [E_loc]; [n]', '[n, D]'), EXP, 'torch_npu.npu_grouped_matmul', INSIDE, 0, 4),
      node('wts', 'tensor', 'topk_weights', '[T, top_k]', COMM, 'MoECommMethod.fused_experts', '', 1, 5),
      node('comb', 'op', 'combine', io('[n, D]; [T, top_k]; [T, top_k]', '[T, D]'), COMM, 'dispatch_ffn_combine', INSIDE + '按 topk 收回 token 序。', 0, 5),
      node('out', 'tensor', 'hidden_states', '[T, D]', COMM, 'MoECommMethod.fused_experts', '另返回 expert_token_nums [E_loc]。', 0, 6)
    ],
    edges: [
      ['h', 'disp'], ['ids', 'disp', 'down', '', 70], ['ids', 'comb', 'skirt', 'right'],
      ['disp', 'gmm1'], ['gmm1', 'swiglu'], ['swiglu', 'gmm2'], ['gmm2', 'comb'], ['wts', 'comb'], ['comb', 'out']
    ]
  };

  function moeNodes(hash) {
    var gateName = hash ? 'moe_gating_top_k_hash' : 'moe_gating_top_k';
    var gateSym = hash ? 'torch.ops._C_ascend.moe_gating_top_k_hash' : 'torch.ops._C_ascend.moe_gating_top_k';
    var gateDetail = hash
      ? 'hash 路径 5 槽：scores [T,E]、bias [E]、seq_lens [T]、空槽、expert_num [E]。开 SP 时第一维可为 T/TP。'
      : '默认 num_hash_layers=0 走 moe_gating_top_k。scoring_func=sqrtsoftplus。';
    var gateIn = hash
      ? '[T, E]; [E]; [T]; []; [E]'
      : '[T, E]; [E]';
    return [
      node('h', 'tensor', 'hidden_states', '[T, D]', ROUTER, 'AscendFusedMoERouter._compute_routing', 'npu_rms_norm_cast 之后；路由用 FP32 副本。', 0, 0),
      node('wg', 'weight', 'gate.weight', '[D → E]', ROUTER, 'AscendFusedMoERouter._compute_routing', 'E=' + V.E + '，FP32。', 1, 0),
      node('glinear', 'op', 'F.linear', io('[T, D]; [E, D]', '[T, E]'), ROUTER, 'F.linear', 'gate(hidden)；profiling 是 MatMulV2。输出 scores 再进 gating。', 0, 1),
      node('topk', 'op', gateName, io(gateIn, '[T, top_k]; [T, top_k]'), ROUTER, gateSym, gateDetail + ' 吃的是 scores [T, E]，不是 hidden。', 0, 2),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '', 0, 3),
      node('wts', 'tensor', 'topk_weights', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '', 1, 3),
      node('w1', 'weight', 'expert w1', '[D → 2 × I]', EXP, 'dispatch_ffn_combine', '本地专家 E_loc；I=' + V.I + '；作为 weight1[] 喂给融合核。', 1, 4),
      node('w2', 'weight', 'expert w2', '[I → D]', EXP, 'dispatch_ffn_combine', '作为 weight2[] 喂给融合核。', 2, 4),
      node('fuse', 'fusion', 'dispatch_ffn_combine', io('[T, D]; [E_loc, D, 2×I]; [E_loc, I, D]; [T, top_k]; [E_loc×2I]; [E_loc×D]; [T, top_k]; [T]', '[T, D]; [E_loc]'), COMM, 'torch.ops._C_ascend.dispatch_ffn_combine', 'prefill 常走融合核。点开看内部逻辑。', 0, 4),
      node('shared', 'tensor', 'shared_experts', '[T, D]', MODEL, 'DeepseekV41MoE.forward', 'n_shared_experts=1；与 routed 做 muls_add（×routed_scaling_factor=' + V.rsf + '）。', 1, 5),
      node('out', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV41MoE.forward', '', 0, 5)
    ];
  }
  var moeEdges = [
    ['h', 'glinear'], ['wg', 'glinear'], ['glinear', 'topk'], ['topk', 'ids'], ['topk', 'wts'],
    ['h', 'fuse'], ['w1', 'fuse'], ['w2', 'fuse'], ['ids', 'fuse'], ['wts', 'fuse'],
    ['fuse', 'out'], ['shared', 'out']
  ];
  var moeHashNodes = moeNodes(true);
  var moeNormNodes = moeNodes(true);
  attachInner(moeHashNodes, 'fuse', moeInner);
  attachInner(moeNormNodes, 'fuse', moeInner);
  profileMoe(moeHashNodes, true);
  profileMoe(moeNormNodes, true);

  /* —— 层配方 —— compress_ratio 0/2/1；KV/Index 源层才写 compressor / 跑 QLI。 */
  function buildLayers(V) {
    var layers = [];
    var kvSet = {};
    var idxSet = {};
    V.kvSources.forEach(function (i) { kvSet[i] = true; });
    V.indexSources.forEach(function (i) { idxSet[i] = true; });
    for (var i = 0; i < V.numLayers; i++) {
      var r = V.compressRatios[i];
      var attn = r === 0 ? 'swa' : r === 2 ? (kvSet[i] ? 'c2' : 'c2c') : (i === V.candidateSource ? 'c1' : idxSet[i] ? 'c1i' : 'c1c');
      var name = r === 0 ? 'SWA' : r === 2 ? 'C2A' : 'C1A';
      layers.push({ attn: attn, mlp: 'moe', title: name + ' + MoE', engram: V.engramLayers.indexOf(i) >= 0 });
    }
    return layers;
  }
  function arithSpan(idxs) {
    var a = idxs[0] + 1;
    var step = idxs.length > 1 ? idxs[1] - idxs[0] : 2;
    return 'L' + a + '+' + step + 'i（i:0-' + (idxs.length - 1) + '）';
  }
  function buildSections(V) {
    var n = V.numLayers;
    var c2src = [];
    var c2con = [];
    var c1idx = [];
    var c1con = [];
    var kvSet = {};
    var idxSet = {};
    V.kvSources.forEach(function (i) { kvSet[i] = true; });
    V.indexSources.forEach(function (i) { idxSet[i] = true; });
    for (var i = 0; i < n; i++) {
      var r = V.compressRatios[i];
      if (r === 2) {
        if (kvSet[i]) c2src.push(i);
        else c2con.push(i);
      } else if (r === 1) {
        if (i === V.candidateSource) continue;
        if (idxSet[i]) c1idx.push(i);
        else c1con.push(i);
      }
    }
    return [
      { title: 'SWA + MoE', from: 0, to: 1,
        note: 'compress_ratio=0，纯滑动窗口。L2 进层前走 Engram（fused_engram_gate）；图按无 Engram 的 SWA 画。',
        attn: 'swa', mlp: 'moe' },
      { title: arithSpan(c2src) + ' · C2A 源层 + MoE', from: c2src[0], to: c2src[c2src.length - 1],
        note: 'compress_ratio=2：环压缩写 long KV + QLI v3（mode=3）。L15 进层前还有 Engram。',
        attn: 'c2', li: 'all', mlp: 'moe' },
      { title: 'C2A 消费层 + MoE', from: c2con[0], to: c2con[c2con.length - 1],
        note: '读共享 C2 压缩 KV 与 topk，不写 compressor、不跑 QLI。',
        attn: 'c2c', mlp: 'moe' },
      { title: 'C1A 源层 + MoE', from: V.candidateSource, to: V.candidateSource,
        note: 'L21：ratio-1 压缩（KV 源）+ QLI v3 candidate_mode=1，写出 block ID 给后续 Index 源。',
        attn: 'c1', li: 'all', mlp: 'moe' },
      { title: arithSpan(c1idx) + ' · C1A Index 源 + MoE', from: c1idx[0], to: c1idx[c1idx.length - 1],
        note: 'QLI v3 candidate_mode=2，在 L21 的 candidate blocks 上过滤后再 TopK。不写 long KV。',
        attn: 'c1i', li: 'all', mlp: 'moe' },
      { title: 'C1A 消费层 + MoE', from: c1con[0], to: c1con[c1con.length - 1],
        note: '复用最近 Index 源的 topk 与 L21 的压缩 KV。',
        attn: 'c1c', mlp: 'moe' }
    ];
  }
  var layers = buildLayers(V);

  var graph = {
    source: '算子顺序来自 vllm-ascend AscendDeepseekV41ForCausalLM / dsa_v41。shape 只含 config 常量、核固定维和计算公式。',
    dims: {
      T: '本卡本步参与计算的 token。prefill 常为本步 batched tokens，开 SP 后再 /TP；decode 可为 max_num_seqs 或 graph pad 后的长度。MoE 若再做 SP，门控第一维是 T/TP。',
      B: '本卡请求数 ≈ 全局 batch / DP。block_table 第一维。',
      B1: 'cu_seqlens_q 长度 = B+1（一维）。',
      tile: 'SparseFlashMla / QLI 末尾 INT32 标量（核 tile / page 属性）。',
      S: '序列 / 调度表长度。来自 metadata.query_start_loc / seq_lens，随各请求上下文长度变化。',
      D: 'hidden_size。模型定义常量，config.json 为 ' + V.D + '。',
      hc: 'mHC 流数 hc_mult。模型定义常量，config.json 为 4。',
      mix_hc: 'hc_fn 输出宽。公式 mix_hc=(2+hc_mult)×hc_mult=24。',
      hc_parts: 'hc_attn_scale / hc_ffn_scale 长度。模型参数写成 3，对应 Sinkhorn 拆出的 pre / post / comb。',
      hc_head_scale: 'V4.1 末层不用 hc_head；用上一层 hc_pre 吐出的 pre_mix 做 hc_collapse。',
      kd: 'RMS / reduce 后 keepdim 占位维。算子实现写死为 1。',
      B_npu: 'npu_hc_post 调用前 unsqueeze(0) 的伪 batch。model.py hc_post 写死为 1。',
      S1: 'RoPE 前 unsqueeze(1) 的伪序列维。对 q/kv/o 写死为 1。',
      G_li: 'Lightning Indexer topk 输出中间维。核实现上恒为 1。',
      q_lora: 'q_lora_rank。模型定义常量，config.json 为 ' + V.q_lora + '。',
      d_h: 'head_dim（DSA KV 潜变量宽度同此）。模型定义常量，config.json 为 512。',
      d_rot: 'qk_rope_head_dim。模型定义常量，config.json 为 64。',
      H_q: '本卡 query 头数 = num_attention_heads / TP。num_attention_heads=' + V.heads + '。',
      H_kv: 'num_key_value_heads。模型定义常量，config.json 为 1（MQA）。PA_BBND 第三维；Scatter 写入时常挤掉写成三维。',
      slot: 'ScatterNdUpdateSk 的 index 末维。核固定为 2（page 内偏移）。',
      nz0: 'NZ 权重第 1 维 = 逻辑输出行 / nz_c。',
      nz1: 'NZ 权重第 2 维 = 逻辑输入列 / nz_r。',
      nz_r: 'NZ 分形行块。Cube 固定 16。',
      nz_c: 'NZ 分形列块。Cube 固定 32。',
      H_idx: 'index_n_heads。模型定义常量 ' + V.index_n_heads + '，QLI 不随 TP 切分。',
      d_idx: 'index_head_dim。模型定义常量，config.json 为 128。',
      topk: 'index_topk。模型定义常量，config.json 为 ' + V.index_topk + '。',
      top_k: 'num_experts_per_tok。模型定义常量，config.json 为 6。',
      vocab: 'vocab_size。模型定义常量，config.json 为 129280。',
      E: 'n_routed_experts。模型定义常量，config.json 为 ' + V.E + '。',
      E_loc: '本卡本地专家数 = n_routed_experts / EP。EP 铺满卡时 EP=DP×TP。',
      I: 'moe_intermediate_size。模型定义常量，config.json 为 ' + V.I + '。gate_up 宽 2×I。',
      n: 'dispatch 后落到本卡的 token×专家 行数。理论上界约 T×top_k（再按 EP 切开，图模式常 pad）。',
      o_lora: 'o_lora_rank。模型定义常量，config.json 为 1024。',
      n_g: '本卡 o_proj 组数 = o_groups / TP。o_groups=' + V.o_groups + '。',
      g_h: 'o_proj 组内隐维 = (num_attention_heads×head_dim) / o_groups，与 TP 无关。',
      coff: 'V4.1 不用 V4 的 coff overlap；C2 用 ring state（2×d_h），C1 无 ring。',
      cmp_ratio: '本层 compress_ratios[layer_idx]。0=SWA，2=C2A，1=C1A。',
      d_cmp: '压缩头维。attn Compressor 用 head_dim；Indexer Compressor 用 index_head_dim。',
      state_dim: 'C2 ring state 宽 = 2×head_dim。C1 无独立 state cache。',
      T_cmp: '压缩后新写出的 token 数。≈ 本步可闭合的压缩窗个数，量级 T/cmp_ratio。',
      N_blk: '该种 KV/Indexer/压缩 cache 分配到的 page 数。由 KV 管理器按显存和 max_model_len 算出。',
      B_swa: 'SWA page 容量。等于 sliding_window，config.json 为 128。',
      B_cmp: '压缩 KV 与 Indexer K 的 page 容量 = B_swa / cmp_ratio（C2 为 /2，C1 为 /1）。',
      B_kv: '历史别名，等同 B_swa 或 B_cmp，以具体算子为准。',
      bl_s: 'Indexer 物理 page 宽，与 B_cmp 相同。',
      m_bl: 'block_table 第二维 ≈ max_model_len / 该路径 page 的 token 跨度 + 1。',
      m_bl_swa: 'SWA block_table 宽，计算同 m_bl，可见范围再按 sliding_window 截断。',
      m_bl_cmp: '压缩路径 block_table 宽。page 跨度为 storage_block_size×cmp_ratio。',
      nope: 'nope_head_dim = head_dim − qk_rope_head_dim。'
    },
    bookends: {
      head: [{ id: 'embed', label: 'Embedding' }],
      tail: [
        { id: 'fnorm', label: 'HC Collapse + Norm' },
        { id: 'lmhead', label: 'LM Head' }
      ]
    },
    sections: buildSections(V),
    layers: layers,
    modules: {
      hc_pre: {
        label: 'mHC Pre',
        title: 'npu_hc_pre_v3',
        summary: '多流 → 单流；吐出 post / comb。点开看 inv_rms / linear / Sinkhorn。',
        nodes: hcPreNodes,
        edges: hcPreEdges
      },
      hc_post: {
        label: 'mHC Post',
        title: 'npu_hc_post',
        summary: '单流写回多流 residual。API torch.ops._C_ascend.npu_hc_post。',
        nodes: hcPostNodes,
        edges: hcPostEdges
      },
      swa: {
        label: 'SWA',
        title: 'Sliding Window Attention',
        summary: 'compress_ratio=0：MLA prolog 写 SWA cache，npu_sparse_flash_mla 只看窗口 KV。',
        nodes: swaPack.nodes,
        edges: swaPack.edges
      },
      c2: {
        label: 'C2A',
        title: 'C2A 源层 · ring compressor + QLI',
        summary: 'compress_ratio=2：环压缩写 long KV，QLI v3 选 topk。',
        nodes: c2Pack.nodes,
        edges: c2Pack.edges
      },
      c2c: {
        label: 'C2A 消费',
        title: 'C2A 消费层 · 共享 KV / topk',
        summary: '不写 compressor、不跑 QLI；npu_sparse_flash_mla 读共享压缩 KV。',
        nodes: c2cPack.nodes,
        edges: c2cPack.edges
      },
      c1: {
        label: 'C1A 源',
        title: 'C1A KV+Index+candidate 源',
        summary: 'L21：ratio-1 压缩 + QLI v3 candidate_mode=1。',
        nodes: c1Pack.nodes,
        edges: c1Pack.edges
      },
      c1i: {
        label: 'C1A Index',
        title: 'C1A Index 源 · candidate 过滤',
        summary: 'QLI v3 candidate_mode=2；不写 long KV。',
        nodes: c1iPack.nodes,
        edges: c1iPack.edges
      },
      c1c: {
        label: 'C1A 消费',
        title: 'C1A 消费层 · 共享 KV / topk',
        summary: '复用 L21 压缩 KV 与最近 Index 源 topk。',
        nodes: c1cPack.nodes,
        edges: c1cPack.edges
      },
      li: {
        label: 'LI',
        title: 'npu_quant_lightning_indexer_v3',
        summary: '仅 Index 源层。wq_b + RoPE + weights_proj → npu_quant_lightning_indexer_v3。',
        nodes: liNodes,
        edges: liEdges
      },
      moe_hash: {
        label: 'MoE',
        title: 'moe_gating_top_k_hash + dispatch_ffn_combine',
        summary: 'num_hash_layers>0 时前若干层走 hash 路由 + dispatch_ffn_combine；另加 shared expert。',
        nodes: moeHashNodes,
        edges: moeEdges
      },
      moe: {
        label: 'MoE',
        title: 'moe_gating_top_k + dispatch_ffn_combine',
        summary: 'sqrtsoftplus 路由后 dispatch_ffn_combine；另加 shared expert。',
        nodes: moeNormNodes,
        edges: moeEdges
      },
      resid: {
        label: 'Norm',
        title: 'Layer Norms',
        summary: 'attn 前 npu_rms_norm；FFN 前 npu_rms_norm_cast（同时给 FP32 路由）。',
        nodes: [
          node('ninw', 'weight', 'input_layernorm', '[D]', LN, 'AscendRMSNorm', 'γ 向量，长度 D。', 1, 0),
          node('nin', 'op', 'npu_rms_norm', io('[T, D]; [D]', '[T, D]; [T, kd]'), LN, 'torch_npu.npu_rms_norm', 'npu_hc_pre_v3 之后、注意力之前。', 0, 0),
          node('npostw', 'weight', 'post_attention_layernorm', '[D]', LN, 'AscendRMSNorm', 'γ 向量，长度 D。', 1, 1),
          node('npost', 'op', 'npu_rms_norm_cast', io('[T, D]; [D]', '[T, D]; [T, D]'), MODEL, 'torch.ops._C_ascend.npu_rms_norm_cast', 'FFN 前；第二路 FP32 给 gate。', 0, 1)
        ],
        edges: [['ninw', 'nin'], ['npostw', 'npost']]
      },
      embed: {
        label: 'Embedding',
        title: 'Embedding',
        summary: '查表后 repeat 成 hc 流。',
        nodes: [
          node('idx', 'op', 'Index', io('[B, S]; [T]', '[T]'), RUN, 'torch.index_select', '从 batch token 表取本步 id。', 0, 0),
          node('ids', 'tensor', 'input_ids', '[T]', MODEL, 'DeepseekV41Model.forward', '', 0, 1),
          node('ge', 'op', 'GreaterEqual', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '词表切分掩码。', 0, 2),
          node('lt', 'op', 'Less', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 3),
          node('land', 'op', 'LogicalAnd', io('[T]; [T]', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 4),
          node('sub', 'op', 'Sub', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 5),
          node('mul', 'op', 'Mul', io('[T]; [T]', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 6),
          node('ew', 'weight', 'embed_tokens', '[vocab → D]', VEMB, 'AscendVocabParallelEmbedding', 'vocab=129280，D=' + V.D + '。', 1, 7),
          node('emb', 'op', 'GatherV2', io('[vocab/TP, D]; [T]; []', '[T, D]'), VEMB, 'UnquantizedEmbeddingMethod.embedding', '词表按 TP 切分；第 3 槽为 gather 轴（固定 0 或 1）。', 0, 7),
          node('rep', 'op', 'unsqueeze + repeat', io('[T, D]', '[T, hc, D]'), MODEL, 'DeepseekV41Model.forward', 'unsqueeze(1).repeat(1, hc_mult, 1)，hc=4。', 0, 8),
          node('eh', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV41Model.forward', '送进第 1 层 hc_pre。', 0, 9)
        ],
        edges: [
          ['idx', 'ids'], ['ids', 'ge'], ['ge', 'lt'], ['lt', 'land'], ['land', 'sub'], ['sub', 'mul'],
          ['mul', 'emb'], ['ew', 'emb'], ['emb', 'rep'], ['rep', 'eh']
        ]
      },
      fnorm: {
        label: 'HC Collapse + Norm',
        title: 'HC Collapse + Final Norm',
        summary: '用末层 hc_pre 的 pre_mix 做加权求和收成单流，再 model.norm。',
        nodes: [
          node('nh', 'tensor', 'L40 hidden_states', '[T, hc, D]', MODEL, 'DeepseekV41Model.forward', '最后一层 hc_post 输出。', 0, 0),
          node('pm', 'tensor', 'pre_mix', '[T, hc]', MODEL, 'DeepseekV41DecoderLayer.hc_pre', '末层 FFN 半层 npu_hc_pre_v3 吐出的加权系数。', 1, 0),
          node('hh', 'op', 'hc_collapse', io('[T, hc, D]; [T, hc]', '[T, D]'), MODEL, 'DeepseekV41DecoderLayer.hc_collapse', '(pre_mix.unsqueeze(-1) * x).sum(-2)。', 0, 1),
          node('ng', 'weight', 'norm', '[D]', LN, 'AscendRMSNorm', 'γ 向量，长度 D。', 1, 2),
          node('nn', 'op', 'npu_rms_norm', io('[T, D]; [D]', '[T, D]; [T, kd]'), LN, 'torch_npu.npu_rms_norm', 'self.norm(hidden_states)。', 0, 2),
          node('no', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV41Model.forward', '送给 LM head。', 0, 3)
        ],
        edges: [
          ['nh', 'hh', 'down', 'src'], ['pm', 'hh'], ['hh', 'nn'], ['ng', 'nn'], ['nn', 'no']
        ]
      },
      lmhead: {
        label: 'LM Head',
        title: 'LM Head',
        summary: '隐状态投到词表，greedy 采样 ArgMax。',
        nodes: [
          node('lh', 'tensor', 'hidden_states', '[T, D]', VEMB, 'AscendLogitsProcessor._apply_head', '', 0, 0),
          node('lw', 'weight', 'lm_head', '[D → vocab]', VEMB, 'ParallelLMHead', 'vocab=129280。', 1, 0),
          node('lg', 'op', 'F.linear', io('[T, D]; [vocab, D]', '[T, vocab]'), VEMB, 'AscendLogitsProcessor._apply_head', '量化时改 npu_quant_matmul。', 0, 1),
          node('lo', 'tensor', 'logits', '[T, vocab]', VEMB, 'AscendLogitsProcessor._get_logits', '', 0, 2),
          node('am', 'op', 'ArgMaxV2', io('[T, vocab]', '[T]'), SAMP, 'AscendSampler.greedy_sample', '', 0, 3),
          node('tok', 'tensor', 'next_token', '[T]', SAMP, 'AscendSampler.greedy_sample', '', 0, 4)
        ],
        edges: [
          ['lh', 'lg', 'down', 'src'], ['lw', 'lg'], ['lg', 'lo'], ['lo', 'am'], ['am', 'tok']
        ]
      }
    }
  };

  graph.shapeTerms = Object.keys(graph.dims).map(function (key) {
    return { key: key, text: graph.dims[key] };
  });

  graph.layout = function (sec, api) {
    var mods = this.modules;
    var attnKey = sec.attn;
    var attn = mods[attnKey];
    var mlp = mods[sec.mlp];
    var li = sec.li ? mods.li : null;
    var resid = mods.resid;
    var hcPre = mods.hc_pre;
    var hcPost = mods.hc_post;
    var W = 150;
    var H = 62;
    var CX = 280;

    function rec(mod, id) {
      if (!mod) return null;
      for (var i = 0; i < mod.nodes.length; i++) {
        if (mod.nodes[i].id === id) return mod.nodes[i];
      }
      return null;
    }
    function cx(center, w) {
      return center - w / 2;
    }
    var add = api.add;
    var link = api.link;
    var y = 8;

    // attn half: hc_pre → norm → attn → hc_post
    add('h-in', 'tensor', rec(hcPre, 'h'), 'hc_pre', cx(CX, W), y, W, H);
    link('h-in', 'hc1');
    y += 118;
    add('hc1', 'fusion', rec(hcPre, 'pre'), 'hc_pre', cx(CX, 210), y, 210, H);
    link('hc1', 'n-in');
    y += 116;
    add('n-in', 'op', rec(resid, 'nin'), 'resid', cx(CX, 220), y, 220, H);
    add('n-in-w', 'weight', rec(resid, 'ninw'), 'resid', cx(CX + 220, W), y, W, H);
    link('n-in-w', 'n-in');
    /* 从 rms_norm 左部落到 hidden_states，和左边去 KV 的 skirt 错开，避免折线看起来像双向。 */
    link('n-in', 'a-h', 'down', '', -50);
    y += 148;

    add('a-h', 'tensor', rec(attn, 'h'), attnKey, cx(CX - 50, W), y, W, H);
    add('a-wa', 'weight', rec(attn, 'wa'), attnKey, cx(CX + 140, W), y, W, H);
    link('a-h', 'a-qa');
    link('a-wa', 'a-qa');
    y += 108;
    add('a-qa', 'op', rec(attn, 'qa'), attnKey, cx(CX, 210), y, 210, H);
    link('a-qa', 'a-qn');
    y += 108;
    add('a-qn', 'op', rec(attn, 'qn'), attnKey, cx(CX, 250), y, 250, H);
    if (li) {
      add('a-qr', 'tensor', rec(li, 'qr'), 'li', 690, y, W, H);
      link('a-qn', 'a-qr', 'right');
    }
    y += 108;
    add('a-qb', 'op', rec(attn, 'qb'), attnKey, cx(CX, 210), y, 210, H);
    add('a-wb', 'weight', rec(attn, 'wb'), attnKey, 470, y, W, H);
    link('a-qn', 'a-qb');
    link('a-wb', 'a-qb', 'left');
    link('a-qb', 'a-qrope');
    y += 140;
    add('a-wkv', 'weight', rec(attn, 'wkv'), attnKey, cx(CX + 160, W), y, W, H);
    link('a-h', 'a-kvm', 'skirt', 'gutter');
    link('a-wkv', 'a-kvm');
    y += 120;
    add('a-qrope', 'op', rec(attn, 'qrope'), attnKey, cx(CX - 80, 230), y, 230, H);
    add('a-kvm', 'op', rec(attn, 'kvm'), attnKey, cx(CX + 160, 200), y, 200, H);
    link('a-kvm', 'a-kvn');
    y += 120;
    add('a-q', 'tensor', rec(attn, 'q'), attnKey, cx(CX - 80, W), y, W, H);
    add('a-kvn', 'op', rec(attn, 'kvn'), attnKey, cx(CX + 160, 180), y, 180, H);
    link('a-qrope', 'a-q');
    link('a-kvn', 'a-kvr');
    y += 120;
    add('a-kvr', 'op', rec(attn, 'kvr'), attnKey, cx(CX + 160, 230), y, 230, H);
    link('a-kvr', 'a-swa');
    y += 120;
    var cacheY = y;
    add('a-swa', 'cache', rec(attn, 'swa'), attnKey, cx(CX + 160, W), cacheY, W, H);

    if (li) {
      add('a-qli', 'op', rec(li, 'qli'), 'li', 690, y - 140, W, H);
      add('a-wq', 'weight', rec(li, 'wq'), 'li', 860, y - 140, 160, H);
      link('a-qr', 'a-qli', 'down', 'src');
      link('a-wq', 'a-qli', 'left');
      add('a-qirope', 'op', rec(li, 'qirope'), 'li', 690, y, W, H);
      add('a-kcache', 'cache', rec(li, 'kcache'), 'li', 860, y, 160, H);
      link('a-qli', 'a-qirope');
      add('a-qi', 'tensor', rec(li, 'qi'), 'li', 690, y + 140, W, H);
      link('a-qirope', 'a-qi');
      y += 260;
      add('a-li', 'op', rec(li, 'li'), 'li', 690, y, 330, H);
      link('a-qi', 'a-li', 'down', 'src');
      link('a-kcache', 'a-li', 'down', 'src', -40);
      link('a-li', 'a-topk', 'down', 'src');
    }

    if (rec(attn, 'ckv')) {
      if (rec(attn, 'acmp')) {
        y += 108;
        add('a-acmp', 'fusion', rec(attn, 'acmp'), attnKey, 230, y, 180, H);
        add('a-ckv', 'cache', rec(attn, 'ckv'), attnKey, 480, y, 180, H);
        link('a-h', 'a-acmp', 'skirt', 'gutter');
        link('a-acmp', 'a-ckv', 'right');
      } else {
        /* 消费层：和 SWA cache 同一行靠右，两条下行分别落在 SFA 上。 */
        add('a-ckv', 'cache', rec(attn, 'ckv'), attnKey, 520, cacheY, 160, H);
      }
    }

    y += 116;
    var sfaW = (li || rec(attn, 'ckv')) ? 600 : 474;
    add('a-sfa', 'op', rec(attn, 'sfa'), attnKey, 36, y, sfaW, H);
    add('a-topk', 'tensor', li ? rec(li, 'topk') : rec(attn, 'topk'), li ? 'li' : attnKey, li ? 780 : 700, y, W, H);
    link('a-q', 'a-sfa', 'down', 'src');
    link('a-swa', 'a-sfa', 'down', 'src');
    link('a-topk', 'a-sfa', 'left');
    if (rec(attn, 'ckv')) link('a-ckv', 'a-sfa', 'down', 'src');
    link('a-sfa', 'a-ao');
    y += 140;
    add('a-ao', 'tensor', rec(attn, 'ao'), attnKey, cx(CX - 120, W), y, W, H);
    link('a-ao', 'a-orope');
    y += 100;
    add('a-orope', 'op', rec(attn, 'orope'), attnKey, cx(CX, 250), y, 250, H);
    add('a-woa', 'weight', rec(attn, 'woa'), attnKey, cx(CX + 250, W), y, W, H);
    link('a-orope', 'a-oa');
    link('a-woa', 'a-oa');
    y += 108;
    add('a-oa', 'op', rec(attn, 'oa'), attnKey, cx(CX, 250), y, 250, H);
    add('a-wob', 'weight', rec(attn, 'wob'), attnKey, cx(CX + 250, W), y, W, H);
    link('a-oa', 'a-ob');
    link('a-wob', 'a-ob');
    y += 108;
    add('a-ob', 'op', rec(attn, 'ob'), attnKey, cx(CX, 210), y, 210, H);
    link('a-ob', 'hc1p');
    y += 116;
    add('hc1p', 'op', rec(hcPost, 'op'), 'hc_post', cx(CX, 200), y, 200, H);
    link('hc1p', 'hc2');
    y += 136;

    // ffn half
    add('hc2', 'fusion', rec(hcPre, 'pre'), 'hc_pre', cx(CX, 210), y, 210, H);
    link('hc2', 'n-post');
    y += 116;
    add('n-post', 'op', rec(resid, 'npost'), 'resid', cx(CX, 230), y, 230, H);
    add('n-post-w', 'weight', rec(resid, 'npostw'), 'resid', cx(CX + 230, W), y, W, H);
    link('n-post-w', 'n-post');
    /* 从 rms_norm_cast 左部落进 MoE hidden，躲开右边 layernorm 权重虚线。 */
    link('n-post', 'm-h', 'down', '', -50);
    y += 140;

    add('m-h', 'tensor', rec(mlp, 'h'), sec.mlp, cx(CX - 50, W), y, W, H);
    add('m-wg', 'weight', rec(mlp, 'wg'), sec.mlp, cx(CX + 140, W), y, W, H);
    link('m-h', 'm-glinear');
    link('m-wg', 'm-glinear');
    y += 108;
    add('m-glinear', 'op', rec(mlp, 'glinear'), sec.mlp, cx(CX, 180), y, 180, H);
    link('m-glinear', 'm-gate');
    y += 108;
    add('m-gate', 'op', rec(mlp, 'topk'), sec.mlp, cx(CX, 240), y, 240, H);
    link('m-gate', 'm-ids');
    link('m-gate', 'm-wts');
    y += 108;
    add('m-ids', 'tensor', rec(mlp, 'ids'), sec.mlp, cx(CX - 120, W), y, W, H);
    add('m-wts', 'tensor', rec(mlp, 'wts'), sec.mlp, cx(CX + 120, W), y, W, H);
    link('m-ids', 'm-fuse', 'skirt', 'out');
    link('m-wts', 'm-fuse', 'skirt', 'right');
    link('m-h', 'm-fuse', 'skirt', 'gutter');
    y += 108;
    add('m-w1', 'weight', rec(mlp, 'w1'), sec.mlp, cx(CX - 120, W), y, W, H);
    add('m-w2', 'weight', rec(mlp, 'w2'), sec.mlp, cx(CX + 120, W), y, W, H);
    link('m-w1', 'm-fuse');
    link('m-w2', 'm-fuse');
    y += 108;
    add('m-fuse', 'fusion', rec(mlp, 'fuse'), sec.mlp, 70, y, 420, H);
    add('m-shared', 'tensor', rec(mlp, 'shared'), sec.mlp, 520, y, W, H);
    link('m-fuse', 'm-out');
    link('m-shared', 'm-out');
    y += 108;
    add('m-out', 'tensor', rec(mlp, 'out'), sec.mlp, cx(CX, W), y, W, H);
    link('m-out', 'hc2p');
    y += 108;
    add('hc2p', 'op', rec(hcPost, 'op'), 'hc_post', cx(CX, 200), y, 200, H);
    y += H + 28;

    var attnIds = [];
    var liIds = [];
    var mlpIds = [];
    api.scene.nodes.forEach(function (n) {
      if (n.id.indexOf('a-') === 0) {
        if (n.id.indexOf('a-q') === 0 && li && (n.id === 'a-qr' || n.id === 'a-wq' || n.id === 'a-qli' || n.id === 'a-qirope' || n.id === 'a-qi' || n.id === 'a-kcache' || n.id === 'a-li' || n.id === 'a-topk')) {
          liIds.push(n.id);
        } else if (n.id === 'a-kcache' || n.id === 'a-li' || n.id === 'a-topk' || n.id === 'a-wq' || n.id === 'a-qli' || n.id === 'a-qirope' || n.id === 'a-qi' || n.id === 'a-qr') {
          liIds.push(n.id);
        } else {
          attnIds.push(n.id);
        }
      }
      if (n.id.indexOf('m-') === 0) mlpIds.push(n.id);
    });
    api.frame(['hc1'], 'mHC');
    api.frame(['hc2'], 'mHC');
    api.frame(attnIds, attn.label + ' Attention');
    if (li) api.frame(liIds, 'Quant Lightning Indexer');
    api.frame(mlpIds, 'MoE');
    api.scene.height = y;
    return api.scene;
  };

  profileBookends(graph.modules);
  return graph;
  }

  var models = root.PAE_VLLM_MODELS || (root.PAE_VLLM_MODELS = []);
  VARIANTS.forEach(function (V) {
    models.push({
      id: V.id,
      label: V.label,
      versions: [{ id: '0.30', graph: 'dsa' }],
      graphs: { dsa: buildGraph(V) }
    });
  });
})(typeof window !== 'undefined' ? window : globalThis);
