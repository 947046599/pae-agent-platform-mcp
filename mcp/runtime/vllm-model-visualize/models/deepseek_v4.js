/* DeepSeek-V4-Flash / DeepSeek-V4-Pro on vllm-ascend releases/v0.30.0。
 * 两模型共用 DeepseekV4ForCausalLM / AscendDeepseekV4ForCausalLM（model_type=deepseek_v4），
 * 算子完全一致，仅 dims 与 compress_ratios 层配方不同：
 *   Flash: 43 层，D=4096，256 专家，SWA×2 + C4/C128 交替 + C4。
 *   Pro:   61 层，D=7168，384 专家，C128×2 + C4/C128 交替 + C4。
 * 入口：models/__init__.py 注册 DeepseekV4ForCausalLM
 *   → models/deepseek_v4/model.py AscendDeepseekV4ForCausalLM。
 * Embedding 后 unsqueeze 成 [T, hc, hidden]（hc_mult=4）。
 * 每层：npu_hc_pre_v2 → input_layernorm → DSA attn → npu_hc_post
 *       → npu_hc_pre_v2 → npu_rms_norm_cast → MoE → npu_hc_post。
 * 卡片名以 0.30 代码仓 API 为准（同 GLM5 写法）。profiling Name 以
 * 算子结构数据/deepseek_v4_flash算子与shape清单、deepseek_v4_pro算子与shape清单
 * 为准，同一功能写成数组，样本里出现的名字在前。
 * npu_hc_pre_v2 在 0.30 是融合单核；点开可看内部逻辑（inv_rms / linear / Sinkhorn）。
 * compress_ratios 长度 = num_hidden_layers + num_nextn_predict_layers（末条给 MTP 层）。
 *   0=SWA，4=C4/CSA（Indexer+Compressor），128=C128/HCA（仅 Compressor）。
 * 前 numHashLayers(3) 层 MoE 走 moe_gating_top_k_hash；其余走 moe_gating_top_k。
 */
(function (root) {
  var MODEL = 'vllm_ascend/models/deepseek_v4/model.py';
  var DSA = 'vllm_ascend/attention/dsa_v1.py';
  var OPS_DSA = 'vllm_ascend/ops/dsa.py';
  var IDX = 'vllm_ascend/models/deepseek_v4/indexer.py';
  var CMP = 'vllm_ascend/models/deepseek_v4/compressor.py';
  var PLAN = 'vllm_ascend/attention/dsa_attn_kv_plan.py';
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

  // profile 是 kernel_details.csv 的 Name（自定义核常用 Type，与 Name 相同）。同一功能有多个接口时写成数组。
  // 只给 fusion / op 填。Flash 清单：SparseAttnSharedkv / WeightNz / TBMM；Pro 清单：MixedQuantSparseFlashMla / V5 / TQ-BMM。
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
  var PROF_SFA = ['SparseAttnSharedkv', 'MixedQuantSparseFlashMla'];
  var PROF_LI = [
    'VllmQuantLightningIndexer',
    'VllmAscendQuantLightningIndexerV2',
    'QuantLightningIndexer'
  ];
  var PROF_MOE_FUSE = ['DispatchFFNCombine', 'MoeDistributeDispatchV3'];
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
    setProfile(nodes, 'ob', PROF_MM_V3);
    setProfile(nodes, 'qn', ['RmsNormDynamicQuant', 'DynamicMxQuant']);
    setProfile(nodes, 'kvn', ['RmsNorm']);
    setProfile(nodes, 'qrms', ['triton_rms_kernel']);
    setProfile(nodes, 'qrope', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'kvr', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'orope', ['InplacePartialRotaryMul']);
    setProfile(nodes, 'oa', PROF_TBMM);
    setProfile(nodes, 'sfa', PROF_SFA);
    setProfile(nodes, 'acmp', ['Compressor']);
  }
  function profileMoe(nodes, hash) {
    setProfile(nodes, 'glinear', PROF_MM);
    setProfile(nodes, 'topk', hash ? ['MoeGatingTopKHash'] : ['MoeGatingTopK']);
    setProfile(nodes, 'fuse', PROF_MOE_FUSE);
  }
  function profileBookends(mods) {
    setProfile(mods.resid.nodes, 'nin', ['RmsNorm']);
    setProfile(mods.resid.nodes, 'npost', ['RmsNorm']);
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
    { id: 'deepseek_v4_flash', label: 'DeepSeek-V4-Flash', D: 4096, q_lora: 1024, heads: 64, o_groups: 8, I: 2048, E: 256, index_topk: 512, rsf: 1.5, numLayers: 43, numHashLayers: 3, compressRatios: [0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0] },
    { id: 'deepseek_v4_pro', label: 'DeepSeek-V4-Pro', D: 7168, q_lora: 1536, heads: 128, o_groups: 16, I: 3072, E: 384, index_topk: 1024, rsf: 2.5, numLayers: 61, numHashLayers: 3, compressRatios: [128, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0] }
  ];

  function buildGraph(V) {

  /* —— mHC —— model.py：npu_hc_pre_v2 / npu_hc_post。融合单核；点开看内部逻辑步骤。 */
  var hcPreInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', '入核多流 residual。', 0, 0),
      node('flat', 'op', 'flatten', io('[T, hc, D]', '[T, hc×D]'), MODEL, 'hc_pre', INSIDE + 'flatten(2) 成 [T, hc×D]，再 float。', 0, 1),
      node('xf', 'tensor', 'x_flat', '[T, hc×D]', MODEL, 'hc_pre', '', 0, 2),
      node('rms', 'op', 'inv_rms', io('[T, hc×D]', '[T, kd]'), MODEL, 'hc_pre', INSIDE + 'rsqrt(mean(x²)+norm_eps)；对照官方 torch.rsqrt。', 0, 3),
      node('rstd', 'tensor', 'rsqrt', '[T, kd]', MODEL, 'hc_pre', '', 0, 4),
      node('wfn', 'weight', 'hc_fn', '[hc×D → mix_hc]', MODEL, 'hc_attn_fn / hc_ffn_fn', '参数 [mix_hc, hc×D]=[24, ' + (4 * V.D) + ']。', 1, 5),
      node('lin', 'op', 'F.linear', io('[T, hc×D]; [mix_hc, hc×D]', '[T, mix_hc]'), MODEL, 'hc_pre', INSIDE + 'mixes = linear(x_flat, hc_fn) * rsqrt。', 0, 5),
      node('mix', 'tensor', 'mixes', '[T, mix_hc]', MODEL, 'hc_pre', '', 0, 6),
      node('wsc', 'weight', 'hc_scale', '[→ hc_parts]', MODEL, 'hc_attn_scale / hc_ffn_scale', '长度 3；Sinkhorn 三路。', 1, 6),
      node('wbase', 'weight', 'hc_base', '[→ mix_hc]', MODEL, 'hc_attn_base / hc_ffn_base', '长度 24；Sinkhorn 迭代 hc_sinkhorn_iters=20。', 2, 6),
      node('sk', 'op', 'hc_split_sinkhorn', io('[T, mix_hc]; [hc_parts]; [mix_hc]', '[T, hc]; [T, hc]; [T, hc, hc]'), MODEL, 'hc_split_sinkhorn', INSIDE + '拆出 pre / post / comb 三路；对照官方 kernel.hc_split_sinkhorn。', 0, 7),
      node('prew', 'tensor', 'pre', '[T, hc]', MODEL, 'hc_pre', '本步加权系数。', 0, 8),
      node('post', 'tensor', 'post', '[T, hc]', MODEL, 'hc_pre', '留给 npu_hc_post。', 1, 8),
      node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'hc_pre', '留给 npu_hc_post。', 2, 8),
      node('sum', 'op', 'weighted sum', io('[T, hc, D]; [T, hc]', '[T, D]'), MODEL, 'hc_pre', INSIDE + 'y = Σ_hc (pre · x)；收成单流。', 0, 9),
      node('y', 'tensor', 'hidden_states', '[T, D]', MODEL, 'hc_pre', '单流出核。', 0, 10)
    ],
    edges: [
      ['h', 'flat'], ['flat', 'xf'], ['xf', 'rms'], ['rms', 'rstd'], ['rstd', 'lin'],
      ['xf', 'lin', 'skirt', 'right'], ['wfn', 'lin', 'left'], ['lin', 'mix'],
      ['mix', 'sk', 'down', 'src'], ['wsc', 'sk'], ['wbase', 'sk'],
      ['sk', 'prew'], ['sk', 'post'], ['sk', 'comb'],
      ['h', 'sum', 'skirt', 'out'], ['prew', 'sum'], ['sum', 'y']
    ]
  };
  var hcPreNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV4DecoderLayer.forward', '多流 residual 形态；hc_mult=4。', 0, 0),
    node('w', 'weight', 'hc_fn / scale / base', '[hc×D → mix_hc]', MODEL, 'hc_attn_fn / hc_ffn_fn', 'mix_hc=24；另含 hc_scale[hc_parts]、hc_base[mix_hc]。', 1, 0),
    node('pre', 'fusion', 'npu_hc_pre_v2', io('[T, hc, D]; [mix_hc, hc×D]; [hc_parts]; [mix_hc]', '[T, D]; [T, hc]; [T, hc, hc]'), MODEL, 'torch.ops._C_ascend.npu_hc_pre_v2', '融合单核：inv_rms + hc_fn 线性 + Sinkhorn + 加权求和。点开看内部。', 0, 1),
    node('y', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', '单流，再进 layernorm / attn / MoE。', 0, 2),
    node('post', 'tensor', 'post', '[T, hc]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', '给 npu_hc_post。', 1, 2),
    node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', '给 npu_hc_post。', 2, 2)
  ];
  var hcPreEdges = [
    ['h', 'pre'], ['w', 'pre'], ['pre', 'y'], ['pre', 'post'], ['pre', 'comb']
  ];
  attachInner(hcPreNodes, 'pre', hcPreInner);
  setProfile(hcPreNodes, 'pre', ['HcPre']);
  setProfile(hcPreInner.nodes, 'rms', ['HcPreInvRms']);
  setProfile(hcPreInner.nodes, 'lin', PROF_MM_V3);
  setProfile(hcPreInner.nodes, 'sk', ['HcPreSinkhorn']);

  var hcPostNodes = [
    node('x', 'tensor', 'branch_out', '[T, D]', MODEL, 'DeepseekV4DecoderLayer.hc_post', '调用前 unsqueeze 成 [B_npu, T, D]。', 0, 0),
    node('res', 'tensor', 'residual', '[T, hc, D]', MODEL, 'DeepseekV4DecoderLayer.forward', 'unsqueeze → [B_npu, T, hc, D]。', 1, 0),
    node('post', 'tensor', 'post', '[T, hc]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', 'unsqueeze → [B_npu, T, hc]。', 2, 0),
    node('comb', 'tensor', 'comb', '[T, hc, hc]', MODEL, 'DeepseekV4DecoderLayer.hc_pre', 'unsqueeze → [B_npu, T, hc, hc]。', 3, 0),
    node('op', 'op', 'npu_hc_post', io('[B_npu, T, D]; [B_npu, T, hc, D]; [B_npu, T, hc]; [B_npu, T, hc, hc]', '[B_npu, T, hc, D]'), MODEL, 'torch.ops._C_ascend.npu_hc_post', '返回再 squeeze 成 [T, hc, D]。', 1, 1),
    node('out', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV4DecoderLayer.hc_post', '多流，交给下一半层或下一层。', 1, 2)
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
      node('qa', 'op', 'npu_quant_matmul', io('[T, D]; [q_lora, D]; [q_lora]; [T]', '[T, q_lora]'), W8, 'torch_npu.npu_quant_matmul', '前序 npu_dynamic_quant；逻辑权重 [q_lora, D]。', 0, 1),
      node('qat', 'tensor', 'q_a', '[T, q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', '', 0, 2),
      node('qn', 'op', 'npu_rms_norm_dynamic_quant', io('[T, q_lora]; [q_lora]', '[T, q_lora]; [T]'), DSA, 'torch.ops._C_ascend.npu_rms_norm_dynamic_quant', 'W8A8 decode 融合；prefill 可拆 npu_rms_norm + npu_dynamic_quant。', 0, 3),
      node('wb', 'weight', 'wq_b', '[q_lora → H_q × d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'd_h=512；H_q=' + V.heads + '/TP。', 1, 3),
      node('qb', 'op', 'npu_quant_matmul', io('[T, q_lora]; [H_q×d_h, q_lora]; [H_q×d_h]; [T]', '[T, H_q × d_h]'), W8, 'torch_npu.npu_quant_matmul', '再 unflatten 成 [T, H_q, d_h]。', 0, 4),
      node('qrms', 'op', 'apply_dsa_q_rms', io('[T, H_q, d_h]', '[T, H_q, d_h]'), DEV, 'DeviceOperator.apply_dsa_q_rms', '无权重；实现可走 triton_q_rms / q_norm_without_weight。', 0, 5),
      node('qrope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_q, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_q, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'q.unsqueeze(1)；只转 rope 段 d_rot=64；partial_slice=[nope, d_h]。', 0, 6),
      node('q', 'tensor', 'q', '[T, H_q, d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', '', 0, 7),
      node('wkv', 'weight', 'wkv', '[D → d_h]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'DSA KV 潜变量宽度=d_h=512（MQA）。', 1, 1),
      node('kvm', 'op', 'npu_quant_matmul', io('[T, D]; [d_h, D]; [d_h]; [T]', '[T, d_h]'), W8, 'torch_npu.npu_quant_matmul', '可与 wq_a 共用 npu_dynamic_quant。', 1, 2),
      node('kvn', 'op', 'npu_rms_norm', io('[T, d_h]; [d_h]', '[T, d_h]'), LN, 'AscendRMSNorm', 'kv_norm；再 view 成 [T, H_kv, d_h]。', 1, 3),
      node('kvr', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_kv, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_kv, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'H_kv=1（MQA）；kv.view(-1,1,d_h).unsqueeze(1)。', 1, 4),
      node('swa', 'cache', 'swa kv cache', io('[N_blk, B_kv, H_kv, d_h]; [T]; [T, H_kv, d_h]', '[N_blk, B_kv, H_kv, d_h]'), DSA, 'AscendDSAImpl._write_kv_cache', 'quantize=False；slot_mapping 为 [T]（或 [T,2]）；window=128。', 1, 5),
      node('qr', 'tensor', 'qr', '[T, q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', 'q_a 归一化后，Indexer wq_b 吃它。', 2, 3)
    ];
  }
  var mlaEdges = [
    ['h', 'qa'], ['wa', 'qa'], ['qa', 'qat'], ['qat', 'qn'], ['qn', 'qb'], ['wb', 'qb'],
    ['qb', 'qrms'], ['qrms', 'qrope'], ['qrope', 'q'],
    ['h', 'kvm'], ['wkv', 'kvm'], ['kvm', 'kvn'], ['kvn', 'kvr'], ['kvr', 'swa'],
    ['qn', 'qr']
  ];

  var oProjTail = [
    node('ao', 'tensor', 'attn_out', '[T, H_q, d_h]', DSA, 'AscendDSAImpl._forward_attention', 'npu_sparse_attn_sharedkv 输出（MQA）。', 0, 0),
    node('orope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_q, d_h]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_q, d_h]'), DSA, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'o 侧 inverse partial RoPE（可 negate_sin）。', 0, 1),
    node('woa', 'weight', 'wo_a', '[H_q×d_h/n_g → o_lora]×n_g', DSA, 'AscendDSAImpl._wo_a_bmm', '加载后 view 成 [n_g, H_q×d_h/n_g, o_lora]；n_g=o_groups/TP，o_lora=1024。', 1, 2),
    node('oa', 'op', 'npu_transpose_batchmatmul', io('[T, n_g, H_q×d_h/n_g]; [n_g, H_q×d_h/n_g, o_lora]', '[T, n_g, o_lora]'), DSA, 'torch_npu.npu_transpose_batchmatmul', 'attn_out.view(T,n_g,g_h) 后分组 BMM；再 reshape→[T, n_g×o_lora]。FP8 时为 npu_transpose_quant_batchmatmul。', 0, 2),
    node('wob', 'weight', 'wo_b', '[n_g × o_lora → D]', DSA, 'AscendDSAImpl._forward_o_proj', 'RowParallel O up_proj。', 1, 3),
    node('ob', 'op', 'npu_quant_matmul', io('[T, n_g×o_lora]; [D, n_g×o_lora]', '[T, D]'), W8, 'torch_npu.npu_quant_matmul', 'wo_b；W8A8 路径是 npu_quant_matmul。这份 Pro/Flash profiling 实际 launch 的是未量化 MatMulV3 / MatMulV2。', 0, 3),
    node('out', 'tensor', 'hidden_states', '[T, D]', OPS_DSA, 'AscendDeepseekSparseAttention.forward', '回给 npu_hc_post。', 0, 4)
  ];
  var oProjEdges = [
    ['ao', 'orope'], ['orope', 'oa'], ['woa', 'oa'], ['oa', 'ob'], ['wob', 'ob'], ['ob', 'out']
  ];

  /* —— Compressor fusion —— 对齐架构图 Token-level Compressor(C4A/C128A) */
  var compressorInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, D]', CMP, 'Compressor.forward', '', 0, 0),
      node('wkv', 'weight', 'wkv', '[D → coff × d_cmp]', CMP, 'Compressor.forward', 'C4 coff=2；C128 coff=1；attn d_cmp=512，indexer d_cmp=128。', 1, 0),
      node('wgate', 'weight', 'wgate', '[D → coff × d_cmp]', CMP, 'Compressor.forward', 'Gate proj。', 2, 0),
      node('proj', 'op', 'Linear wkv/wgate', io('[T, D]; [coff×d_cmp, D]; [coff×d_cmp, D]', '[T, coff×d_cmp]; [T, coff×d_cmp]'), CMP, 'Compressor.forward', INSIDE + '概念拆分；真实调用只走 fused compressor(hidden, wkv, wgate, state, ape, …)。', 0, 1),
      node('ape', 'weight', 'ape', '[cmp_ratio → coff × d_cmp]', CMP, 'Compressor.forward', '绝对位置嵌入；参数形状 [cmp_ratio, coff×d_cmp]。', 1, 1),
      node('state', 'cache', 'state_cache', '[N_blk, B_kv, 1, state_dim]', CMP, 'AscendCompressorStateCache', 'kv_state∥score_state；state_dim=2×coff×d_cmp；入核前 squeeze(-2)→[N_blk,B_kv,state_dim]。', 2, 1),
      node('rope', 'op', 'compress RoPE + RMSNorm', io('[T, coff×d_cmp]; [cmp_ratio, coff×d_cmp]; [N_blk, B_kv, state_dim]; [d_cmp]', '[T_cmp, d_cmp]; [N_blk, B_kv, state_dim]'), CMP, 'torch.ops._C_ascend.compressor', INSIDE + '整段已在 compressor 融合核内（含 Linear）；APE/softmax → RMSNorm → RoPE。', 0, 2),
      node('kv', 'tensor', 'compressed_kv', '[T_cmp, d_cmp]', CMP, 'Compressor.forward', '写入 compressed / indexer KV cache。', 0, 3)
    ],
    edges: [
      ['h', 'proj', 'down', 'src'], ['wkv', 'proj'], ['wgate', 'proj'],
      ['proj', 'rope'], ['ape', 'rope'], ['state', 'rope'], ['rope', 'kv']
    ]
  };

  /* —— C4 Indexer 侧挂（架构图 CSA / Lightning Indexer） —— */
  var liNodes = [
    node('qr', 'tensor', 'qr', '[T, q_lora]', DSA, 'AscendDSAImpl._mla_prolog_single_stream', '来自注意力 prolog 的 q_norm 结果。', 0, 0),
    node('wq', 'weight', 'indexer.wq_b', '[q_lora → H_idx × d_idx]', IDX, 'DeepseekV4Indexer.forward', 'H_idx=64，d_idx=128。', 1, 0),
    node('qli', 'op', 'npu_quant_matmul', io('[T, q_lora]; [H_idx×d_idx, q_lora]; [H_idx×d_idx]; [T]', '[T, H_idx × d_idx]'), IDX, 'torch_npu.npu_quant_matmul', '再 view 成 [T, H_idx, d_idx]。', 0, 1),
    node('qirope', 'op', 'inplace_partial_rotary_mul', io('[T, S1, H_idx, d_idx]; [T, S1, S1, d_rot]; [T, S1, S1, d_rot]', '[T, S1, H_idx, d_idx]'), IDX, 'torch.ops._C_ascend.inplace_partial_rotary_mul', 'q.unsqueeze(1)；partial_slice 覆盖 rope 段。', 0, 2),
    node('qirot', 'op', 'rotate_activation', io('[T, H_idx, d_idx]', '[T, H_idx, d_idx]'), IDX, 'rotate_activation', 'Hadamard；Indexer compressor.rotate=True 时 K 同步旋转。', 0, 3),
    node('qi', 'tensor', 'q_indexer', '[T, H_idx, d_idx]', IDX, 'DeepseekV4Indexer', '再 quantize_query 后进 lightning indexer。', 0, 4),
    node('cmp', 'fusion', 'compressor', io('[T, D]; [coff×d_idx, D]; [coff×d_idx, D]; [N_blk, B_kv, state_dim]; [cmp_ratio, coff×d_idx]; [d_idx]', '[T_cmp, d_idx]; [N_blk, B_kv, state_dim]'), CMP, 'torch.ops._C_ascend.compressor', 'Indexer 专用 C4A：d_cmp=d_idx=128，rotate=True，coff=2。点开内部。', 1, 1),
    node('kcache', 'cache', 'indexer k/scale cache', io('[N_blk, bl_s, H_kv, d_idx]; [T_cmp]; [T_cmp, d_idx]', '[N_blk, bl_s, H_kv, d_idx]; [N_blk, bl_s, H_kv, kd]'), IDX, 'AscendIndexerOps.quantize_key_and_update_cache', 'layout_k=PA_BBND；scale 约 [N_blk,bl_s,1,1]。', 1, 2),
    node('ww', 'weight', 'weights_proj', '[D → H_idx]', IDX, 'DeepseekV4Indexer.weights_proj', '', 2, 1),
    node('wts', 'op', 'F.linear', io('[T, D]; [H_idx, D]', '[T, H_idx]'), IDX, 'DeepseekV4Indexer._select_topk_serial', '再 × softmax_scale × H_idx^-0.5。', 2, 2),
    node('li', 'op', 'npu_quant_lightning_indexer_v2', io('[T, H_idx, d_idx]; [N_blk, bl_s, H_kv, d_idx]; [T, H_idx]; [T, H_idx]; [N_blk, bl_s, H_kv, kd]; [B, m_bl]', '[T, G_li, topk]'), IDX, 'torch.ops._C_ascend.npu_quant_lightning_indexer_v2', '代码 API 带 v2 后缀。Flash 清单是 VllmQuantLightningIndexer，Pro 清单是 VllmAscendQuantLightningIndexerV2。', 0, 5),
    node('topk', 'tensor', 'topk_indices', '[T, G_li, topk]', IDX, 'DeepseekV4Indexer.forward', '写入 topk_indices_buffer；IndexCache 时可 skip_topk 复用。', 0, 6)
  ];
  var liEdges = [
    ['qr', 'qli'], ['wq', 'qli'], ['qli', 'qirope'], ['qirope', 'qirot'], ['qirot', 'qi'],
    ['cmp', 'kcache'], ['qi', 'li'], ['kcache', 'li'], ['ww', 'wts'], ['wts', 'li'], ['li', 'topk']
  ];
  attachInner(liNodes, 'cmp', compressorInner);
  setProfile(compressorInner.nodes, 'proj', PROF_MM);
  setProfile(liNodes, 'qli', PROF_QMM);
  setProfile(liNodes, 'qirope', ['InplacePartialRotaryMul']);
  setProfile(liNodes, 'wts', PROF_MM);
  setProfile(liNodes, 'li', PROF_LI);
  setProfile(liNodes, 'cmp', ['Compressor']);

  /* —— 三种注意力 —— */
  function buildAttn(kind) {
    var nodes = mlaNodes(kind === 'swa' ? ' compress_ratio=0，只写 SWA cache。' : '');
    var edges = mlaEdges.slice();
    var rowBase = 8;
    if (kind === 'c4' || kind === 'c128') {
      nodes.push(
        node('acmp', 'fusion', 'compressor', io('[T, D]; [coff×d_h, D]; [coff×d_h, D]; [N_blk, B_kv, state_dim]; [cmp_ratio, coff×d_h]; [d_h]', '[T_cmp, d_h]; [N_blk, B_kv, state_dim]'), CMP, 'torch.ops._C_ascend.compressor', (kind === 'c4' ? 'CSA/C4A：cmp_ratio=4，coff=2。' : 'HCA/C128A：cmp_ratio=128，coff=1。') + '点开内部。', 0, rowBase),
        node('ckv', 'cache', 'compressed kv cache', io('[N_blk, B_kv, H_kv, d_h]; [T_cmp]; [T_cmp, d_h]', '[N_blk, B_kv, H_kv, d_h]'), DSA, 'AscendDSAImpl._write_kv_cache', 'quantize=True；架构图 KV cache(compress)。', 1, rowBase)
      );
      edges.push(['h', 'acmp'], ['acmp', 'ckv']);
      attachInner(nodes, 'acmp', compressorInner);
      rowBase += 1;
    }
    if (kind === 'c4') {
      nodes.push(node('topk', 'tensor', 'topk_indices', '[T, G_li, topk]', IDX, 'DeepseekV4Indexer.forward', '侧挂 Indexer 汇入。', 2, rowBase - 1));
    } else if (kind === 'c128') {
      nodes.push(node('topk', 'tensor', 'topk_indices', '—', DSA, 'AscendDSAImpl._forward_attention', 'C128 不跑 Indexer；cmp_mask_mode=3 全压缩路径。', 2, rowBase - 1));
    } else {
      nodes.push(node('topk', 'tensor', 'topk_indices', '—', DSA, 'AscendDSAImpl._forward_attention', 'SWA-only：不传 cmp_kv。', 2, 7));
    }
    var sfaIn = kind === 'swa'
      ? '[T, H_q, d_h]; [N_blk, B_kv, H_kv, d_h]; [B, m_bl_swa]; [H_q]'
      : kind === 'c4'
        ? '[T, H_q, d_h]; [N_blk, B_kv, H_kv, d_h]; [N_blk, B_kv, H_kv, d_h]; [T, G_li, topk]; [B, m_bl_swa]; [B, m_bl_c4]; [H_q]'
        : '[T, H_q, d_h]; [N_blk, B_kv, H_kv, d_h]; [N_blk, B_kv, H_kv, d_h]; [B, m_bl_swa]; [B, m_bl_c128]; [H_q]';
    nodes.push(
      node('sfa', 'op', 'npu_sparse_attn_sharedkv', io(sfaIn, '[T, H_q, d_h]'), PLAN, 'torch.ops._C_ascend.npu_sparse_attn_sharedkv', '非 A5 默认；A5 常改 npu_kv_quant_sparse_attn_sharedkv / sparse_flash_mla（见 dsa_attn_kv_plan）。ori_mask_mode=4；C4/C128 另 cmp_mask_mode=3。', 0, rowBase + 1)
    );
    edges.push(['q', 'sfa'], ['swa', 'sfa'], ['topk', 'sfa']);
    if (kind !== 'swa') edges.push(['ckv', 'sfa']);
    var aoRow = rowBase + 2;
    oProjTail.forEach(function (n) {
      nodes.push(Object.assign({}, n, { row: aoRow + n.row }));
    });
    edges = edges.concat(oProjEdges);
    edges.push(['sfa', 'ao']);
    return { nodes: nodes, edges: edges };
  }

  var swaPack = buildAttn('swa');
  var c4Pack = buildAttn('c4');
  var c128Pack = buildAttn('c128');
  profileMla(swaPack.nodes);
  profileMla(c4Pack.nodes);
  profileMla(c128Pack.nodes);

  /* —— MoE —— HcPre 后：RmsNorm → gate MatMulV2 → MoeGatingTopK(Hash) → dispatch_ffn_combine。
   * 专家 GEMM / SwiGlu 只在融合核内部，不在层视图再画一遍。 */
  var moeInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, D]', COMM, 'MoECommMethod.fused_experts', '', 0, 0),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', COMM, 'MoECommMethod.fused_experts', 'top_k=6；schema 名 expert_idx。', 1, 0),
      node('disp', 'op', 'dispatch', io('[T, D]; [T, top_k]', '[n, D]; [E_loc]'), COMM, 'dispatch_ffn_combine', INSIDE + '按 topk_ids 派发。', 0, 1),
      node('gmm1', 'op', 'npu_grouped_matmul', io('[n, D]; [E_loc, D, 2×I]', '[n, 2 × I]'), EXP, 'torch_npu.npu_grouped_matmul', INSIDE + 'I=' + V.I + '。', 0, 2),
      node('swiglu', 'op', 'npu_swiglu', io('[n, 2×I]', '[n, I]'), MMLP, 'apply_moe_mlp', INSIDE, 0, 3),
      node('gmm2', 'op', 'npu_grouped_matmul', io('[n, I]; [E_loc, I, D]', '[n, D]'), EXP, 'torch_npu.npu_grouped_matmul', INSIDE, 0, 4),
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
      ? '前 3 层（num_hash_layers=3）hash 路由。'
      : 'A2/A3 走 _C_ascend.moe_gating_top_k；scoring_func=sqrtsoftplus。';
    var gateIn = hash
      ? '[T, E]; [E]; [T]; [vocab, top_k]'
      : '[T, E]; [E]';
    return [
      node('h', 'tensor', 'hidden_states', '[T, D]', ROUTER, 'AscendFusedMoERouter._compute_routing', 'npu_rms_norm_cast 之后；路由用 FP32 副本。', 0, 0),
      node('wg', 'weight', 'gate.weight', '[D → E]', ROUTER, 'AscendFusedMoERouter._compute_routing', 'E=' + V.E + '，FP32。', 1, 0),
      node('glinear', 'op', 'F.linear', io('[T, D]; [E, D]', '[T, E]'), ROUTER, 'F.linear', 'gate(hidden)；profiling 是 MatMulV2。输出 scores 再进 gating，不和 topk 核画成一张卡。', 0, 1),
      node('topk', 'op', gateName, io(gateIn, '[T, top_k]; [T, top_k]'), ROUTER, gateSym, gateDetail + ' 吃的是 scores [T, E]，不是 hidden。', 0, 2),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '', 0, 3),
      node('wts', 'tensor', 'topk_weights', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '', 1, 3),
      node('w1', 'weight', 'expert w1', '[D → 2 × I]', EXP, 'dispatch_ffn_combine', '本地专家 E_loc；I=' + V.I + '；作为 weight1[] 喂给融合核。', 1, 4),
      node('w2', 'weight', 'expert w2', '[I → D]', EXP, 'dispatch_ffn_combine', '作为 weight2[] 喂给融合核。', 2, 4),
      node('fuse', 'fusion', 'dispatch_ffn_combine', io('[T, D]; [E_loc, D, 2×I]; [E_loc, I, D]; [T, top_k]; [E_loc]; [E_loc]; [T, top_k]', '[T, D]; [E_loc]'), COMM, 'torch.ops._C_ascend.dispatch_ffn_combine', 'Flash 默认单次融合：dispatch + 专家 FFN + combine。点开看内部逻辑。', 0, 4),
      node('shared', 'tensor', 'shared_experts', '[T, D]', MODEL, 'DeepseekV4MoE.forward', 'n_shared_experts=1；与 routed 做 muls_add（×routed_scaling_factor=' + V.rsf + '）。', 1, 5),
      node('out', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV4MoE.forward', '', 0, 5)
    ];
  }
  var moeEdges = [
    ['h', 'glinear'], ['wg', 'glinear'], ['glinear', 'topk'], ['topk', 'ids'], ['topk', 'wts'],
    ['h', 'fuse'], ['w1', 'fuse'], ['w2', 'fuse'], ['ids', 'fuse'], ['wts', 'fuse'],
    ['fuse', 'out'], ['shared', 'out']
  ];
  var moeHashNodes = moeNodes(true);
  var moeNormNodes = moeNodes(false);
  attachInner(moeHashNodes, 'fuse', moeInner);
  attachInner(moeNormNodes, 'fuse', moeInner);
  profileMoe(moeHashNodes, true);
  profileMoe(moeNormNodes, false);

  /* —— 层配方 —— 由 compress_ratios 逐层推导 attention 类型；前 numHashLayers 层 hash MoE。 */
  function buildLayers(V) {
    var layers = [];
    for (var i = 0; i < V.numLayers; i++) {
      var r = V.compressRatios[i];
      var attn = r === 0 ? 'swa' : r === 4 ? 'c4' : 'c128';
      var name = attn === 'swa' ? 'SWA' : attn === 'c4' ? 'C4' : 'C128';
      var hash = i < V.numHashLayers;
      layers.push({ attn: attn, mlp: hash ? 'moe_hash' : 'moe', title: name + ' + ' + (hash ? 'MoE(hash)' : 'MoE') });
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
    var headR = V.compressRatios[0];
    var headName = headR === 0 ? 'SWA' : headR === 4 ? 'C4' : 'C128';
    var headAttn = headR === 0 ? 'swa' : headR === 4 ? 'c4' : 'c128';
    var c4 = [];
    var c128 = [];
    for (var i = 2; i < n; i++) {
      if (V.compressRatios[i] === 4) c4.push(i);
      else if (V.compressRatios[i] === 128) c128.push(i);
    }
    var c4Rest = c4.slice(1);
    return [
      { title: headName + ' + MoE', from: 0, to: 1,
        note: (headR === 0 ? 'compress_ratio=0，纯滑动窗口' : 'compress_ratio=128，首两层走 HCA/C128') + '；L1–L' + V.numHashLayers + ' MoE 用 hash 路由',
        attn: headAttn, mlp: 'moe_hash' },
      { title: 'C4 / CSA + hash MoE', from: c4[0], to: c4[0],
        note: '首个 CSA/C4：Indexer + Compressor；cmp_ratio=4、coff=2。L' + V.numHashLayers + ' 仍走 hash MoE，与后续 C4 不同。',
        attn: 'c4', li: 'all', mlp: 'moe_hash' },
      { title: arithSpan(c128) + ' · C128 / HCA + MoE', from: c128[0], to: c128[c128.length - 1],
        note: 'compress_ratio=128：无 Indexer；Compressor cmp_ratio=128、coff=1。',
        attn: 'c128', mlp: 'moe' },
      { title: arithSpan(c4Rest) + ' · C4 / CSA + MoE', from: c4Rest[0], to: c4Rest[c4Rest.length - 1],
        note: 'compress_ratio=4：Indexer + Compressor；cmp_ratio=4、coff=2；routed MoE。',
        attn: 'c4', li: 'all', mlp: 'moe' }
    ];
  }
  var layers = buildLayers(V);

  var graph = {
    source: '算子顺序来自 vllm-ascend releases/v0.30.0 的 AscendDeepseekV4ForCausalLM。对齐上游 vLLM 0.30.0。',
    dims: {
      T: '本步实际参与计算的 token 数。由调度器本步 batch 决定（decode 常为 max_num_seqs；prefill 为拼进来的 prompt token 数），上限受 --max-num-batched-tokens 约束。',
      B: '请求 batch 维。由本步请求数决定；ACL graph / decode profiling 常为 1。',
      S: '序列 / 调度表长度。来自 metadata.query_start_loc / seq_lens，随各请求上下文长度变化。',
      D: 'hidden_size。模型定义常量，config.json 为 ' + V.D + '。',
      hc: 'mHC 流数 hc_mult。模型定义常量，config.json 为 4。',
      mix_hc: 'hc_fn 输出宽。由代码 mix_hc=(2+hc_mult)×hc_mult 推导，两模型均为 24。',
      hc_parts: 'hc_attn_scale / hc_ffn_scale 长度。模型参数写成 3，对应 Sinkhorn 拆出的 pre / post / comb。',
      hc_head_scale: 'hc_head_scale 长度。模型参数写成 1（末层 sigmoid 收流，不是三路 Sinkhorn）。',
      kd: 'RMS / reduce 后 keepdim 占位维。算子实现写死为 1。',
      B_npu: 'npu_hc_post 调用前 unsqueeze(0) 的伪 batch。model.py hc_post 写死为 1。',
      S1: 'RoPE 前 unsqueeze(1) 的伪序列维。dsa_v1.py 对 q/kv/o 写死为 1。',
      G_li: 'Lightning Indexer topk 输出中间维。npu_quant_lightning_indexer_v2 实现上恒为 1。',
      q_lora: 'q_lora_rank。模型定义常量，config.json 为 ' + V.q_lora + '。',
      d_h: 'head_dim（DSA KV 潜变量宽度同此）。模型定义常量，config.json 为 512。',
      d_rot: 'qk_rope_head_dim。模型定义常量，config.json 为 64。',
      H_q: '本卡 query 头数 = num_attention_heads / tensor_parallel_size。模型定义 num_attention_heads=' + V.heads + '，故随 --tensor-parallel-size 变（TP=8 时为 ' + (V.heads / 8) + '）。',
      H_kv: 'num_key_value_heads。模型定义常量，config.json 为 1（DSA / MQA）；cache 布局里也固定写 1。',
      H_idx: 'index_n_heads。模型定义常量，config.json 为 64。',
      d_idx: 'index_head_dim。模型定义常量，config.json 为 128。',
      topk: 'index_topk。模型定义常量，config.json 为 ' + V.index_topk + '（Lightning Indexer 选出的压缩 KV 条数）。',
      top_k: 'num_experts_per_tok。模型定义常量，config.json 为 6。',
      vocab: 'vocab_size。模型定义常量，config.json 为 129280。',
      E: 'n_routed_experts。模型定义常量，config.json 为 ' + V.E + '。',
      E_loc: '本卡本地专家数 = n_routed_experts / expert_parallel_size。由 --data-parallel-size / EP 切分决定。',
      I: 'moe_intermediate_size。模型定义常量，config.json 为 ' + V.I + '。',
      n: 'dispatch 后落到本卡的 token×专家 条数。运行时由 topk_ids 与 EP 切分决定，约 T×top_k / EP。',
      o_lora: 'o_lora_rank。模型定义常量，config.json 为 1024。',
      n_g: '本卡 o_proj 组数 = o_groups / TP。模型定义 o_groups=' + V.o_groups + '，随 --tensor-parallel-size 变；亦即 npu_transpose_batchmatmul 的 batch 维。',
      g_h: 'o_proj 组内隐维 = (num_attention_heads×head_dim) / o_groups。由模型常量推导，两模型恒为 4096，与 TP 无关。',
      coff: 'Compressor overlap。compressor.py：compress_ratio==4 时 overlap=True → coff=2；C128 为 1。',
      cmp_ratio: '本层 compress_ratios[layer_idx]。模型定义每层常量：0=SWA，4=C4/CSA，128=C128/HCA。',
      d_cmp: '压缩头维。attn Compressor 用 head_dim=512；Indexer Compressor 用 index_head_dim=128（构造时传入）。',
      state_dim: 'Compressor state 宽。compressor.py：C4 为 2×coff×head_dim=2048；C128 为 2×head_dim=1024；Indexer C4 为 2×coff×index_head_dim=512。',
      T_cmp: '压缩后新写出的 token 数。运行时 ≈ 本步可闭合的压缩窗个数，量级 T/cmp_ratio（decode 常为 0 或 1）。',
      N_blk: '该种 KV/state cache 分配到的 page 数。由 KV cache 管理器按显存、max_model_len 和对应 page 大小算出，不是模型常量。',
      B_kv: '每个 cache page 的容量。查 vllm_ascend/models/layer/attention/layer.py 的 get_dsv4_block_sizes()，键为 --block-size（仅 32/64/128）：表项 [mla, swa, c4_state, c128_state]。SWA 用 [1]（与 --block-size 相同：128/64/32）；压缩 MLA KV 用 [0]（同左）；C4 state 用 [2]（8/4/2）；C128 state 用 [3]（非 A5 为 32/16/8，A5 压缩表为 16/8/4）。',
      bl_s: 'Indexer / PA 核看到的 page 宽。同样来自 get_dsv4_block_sizes()[block_size][0][0]（MLA 列）；Indexer 的 KVCacheSpec.block_size 再乘 compress_ratio=4，供调度器用 token 单位。',
      m_bl: 'block_table 第二维（每条请求最多多少 page）。由 max_model_len 与该路径 page 的 token 跨度算出，约 max_model_len/page_tokens+1。',
      m_bl_swa: 'SWA block_table 宽。page_tokens = get_dsv4_block_sizes()[block_size][0][1]，再按 sliding_window=128 截断可见范围。',
      m_bl_c4: 'C4 压缩路径 block_table 宽。调度 page 跨度为 MLA 列×4（storage_block_size×cmp_ratio）。',
      m_bl_c128: 'C128 压缩路径 block_table 宽。调度 page 跨度为 MLA 列×128。',
      nope: 'nope_head_dim。由 head_dim−qk_rope_head_dim 推导，两模型均为 448。'
    },
    bookends: {
      head: [{ id: 'embed', label: 'Embedding' }],
      tail: [
        { id: 'fnorm', label: 'HC Head + Norm' },
        { id: 'lmhead', label: 'LM Head' }
      ]
    },
    sections: buildSections(V),
    layers: layers,
    modules: {
      hc_pre: {
        label: 'mHC Pre',
        title: 'npu_hc_pre_v2',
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
        summary: 'compress_ratio=0：MLA prolog 写 SWA cache，npu_sparse_attn_sharedkv 只看窗口 KV。',
        nodes: swaPack.nodes,
        edges: swaPack.edges
      },
      c4: {
        label: 'C4',
        title: 'CSA / Compress-4 Attention + Indexer',
        summary: '架构 CSA：compressor(4)+npu_quant_lightning_indexer_v2+npu_sparse_attn_sharedkv（MQA）。',
        nodes: c4Pack.nodes,
        edges: c4Pack.edges
      },
      c128: {
        label: 'C128',
        title: 'HCA / Compress-128 Attention',
        summary: '架构 HCA：compressor(128) 写压缩 KV，不建 Indexer；全压缩路径 cmp_mask_mode=3。',
        nodes: c128Pack.nodes,
        edges: c128Pack.edges
      },
      li: {
        label: 'LI',
        title: 'npu_quant_lightning_indexer_v2',
        summary: '挂在 CSA/C4 旁。Indexer compressor(C4A)→Hadamard→npu_quant_lightning_indexer_v2。',
        nodes: liNodes,
        edges: liEdges
      },
      moe_hash: {
        label: 'MoE',
        title: 'moe_gating_top_k_hash + dispatch_ffn_combine',
        summary: '前 3 层 hash 路由 + dispatch_ffn_combine（use_mega_moe 时可改 mega_moe）+ shared expert。',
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
          node('nin', 'op', 'npu_rms_norm', io('[T, D]; [D]', '[T, D]; [T, kd]'), LN, 'torch_npu.npu_rms_norm', 'npu_hc_pre_v2 之后、注意力之前。', 0, 0),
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
          node('ids', 'tensor', 'input_ids', '[T]', MODEL, 'DeepseekV4Model.forward', '', 0, 1),
          node('ge', 'op', 'GreaterEqual', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '词表切分掩码。', 0, 2),
          node('lt', 'op', 'Less', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 3),
          node('land', 'op', 'LogicalAnd', io('[T]; [T]', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 4),
          node('sub', 'op', 'Sub', io('[T]; []', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 5),
          node('mul', 'op', 'Mul', io('[T]; [T]', '[T]'), VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 6),
          node('ew', 'weight', 'embed_tokens', '[vocab → D]', VEMB, 'AscendVocabParallelEmbedding', 'vocab=129280，D=' + V.D + '。', 1, 7),
          node('emb', 'op', 'GatherV2', io('[T]; [vocab, D]', '[T, D]'), VEMB, 'UnquantizedEmbeddingMethod.embedding', '', 0, 7),
          node('rep', 'op', 'unsqueeze + repeat', io('[T, D]', '[T, hc, D]'), MODEL, 'DeepseekV4Model.forward', 'unsqueeze(1).repeat(1, hc_mult, 1)，hc=4。', 0, 8),
          node('eh', 'tensor', 'hidden_states', '[T, hc, D]', MODEL, 'DeepseekV4Model.forward', '送进第 1 层 hc_pre。', 0, 9)
        ],
        edges: [
          ['idx', 'ids'], ['ids', 'ge'], ['ge', 'lt'], ['lt', 'land'], ['land', 'sub'], ['sub', 'mul'],
          ['mul', 'emb'], ['ew', 'emb'], ['emb', 'rep'], ['rep', 'eh']
        ]
      },
      fnorm: {
        label: 'HC Head + Norm',
        title: 'HC Head + Final Norm',
        summary: '末层多流先 hc_head 收成单流，再 model.norm。',
        nodes: [
          node('nh', 'tensor', 'L43 hidden_states', '[T, hc, D]', MODEL, 'DeepseekV4Model.forward', '最后一层 hc_post 输出。', 0, 0),
          node('hw', 'weight', 'hc_head_fn', '[hc×D → hc]', MODEL, 'DeepseekV4Model.hc_head', '权重 [hc, hc×D]=[4, ' + (4 * V.D) + ']；另有 hc_head_scale[1]、hc_head_base[hc]。', 1, 0),
          node('hh', 'op', 'hc_head', io('[T, hc, D]; [hc, hc×D]; [hc_head_scale]; [hc]', '[T, D]'), MODEL, 'DeepseekV4Model.hc_head', 'flatten → rsqrt → linear → sigmoid(mix×scale+base) → 加权求和。', 0, 1),
          node('ng', 'weight', 'norm', '[D]', LN, 'AscendRMSNorm', 'γ 向量，长度 D。', 1, 2),
          node('nn', 'op', 'npu_rms_norm', io('[T, D]; [D]', '[T, D]; [T, kd]'), LN, 'torch_npu.npu_rms_norm', 'self.norm(hidden_states)。', 0, 2),
          node('no', 'tensor', 'hidden_states', '[T, D]', MODEL, 'DeepseekV4Model.forward', '送给 LM head。', 0, 3)
        ],
        edges: [
          ['nh', 'hh', 'down', 'src'], ['hw', 'hh'], ['hh', 'nn'], ['ng', 'nn'], ['nn', 'no']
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
    link('n-in', 'a-h');
    y += 148;

    add('a-h', 'tensor', rec(attn, 'h'), attnKey, cx(CX - 120, W), y, W, H);
    add('a-wa', 'weight', rec(attn, 'wa'), attnKey, cx(CX + 120, W), y, W, H);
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
    link('a-qb', 'a-qrms');
    y += 140;
    add('a-qrms', 'op', rec(attn, 'qrms'), attnKey, cx(CX - 80, 200), y, 200, H);
    add('a-wkv', 'weight', rec(attn, 'wkv'), attnKey, cx(CX + 160, W), y, W, H);
    link('a-h', 'a-kvm', 'skirt');
    link('a-wkv', 'a-kvm');
    y += 120;
    add('a-qrope', 'op', rec(attn, 'qrope'), attnKey, cx(CX - 80, 230), y, 230, H);
    add('a-kvm', 'op', rec(attn, 'kvm'), attnKey, cx(CX + 160, 200), y, 200, H);
    link('a-qrms', 'a-qrope');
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
    add('a-swa', 'cache', rec(attn, 'swa'), attnKey, cx(CX + 160, W), y, W, H);

    if (li) {
      add('a-qli', 'op', rec(li, 'qli'), 'li', 690, y - 140, W, H);
      add('a-wq', 'weight', rec(li, 'wq'), 'li', 860, y - 140, 160, H);
      link('a-qr', 'a-qli', 'down', 'src');
      link('a-wq', 'a-qli', 'left');
      add('a-qirope', 'op', rec(li, 'qirope'), 'li', 690, y, W, H);
      add('a-icmp', 'fusion', rec(li, 'cmp'), 'li', 860, y, 160, H);
      link('a-qli', 'a-qirope');
      add('a-qirot', 'op', rec(li, 'qirot'), 'li', 690, y + 140, W, H);
      add('a-kcache', 'cache', rec(li, 'kcache'), 'li', 860, y + 140, 160, H);
      link('a-qirope', 'a-qirot');
      link('a-icmp', 'a-kcache', 'down', 'src');
      add('a-qi', 'tensor', rec(li, 'qi'), 'li', 690, y + 280, W, H);
      link('a-qirot', 'a-qi');
      y += 400;
      add('a-li', 'op', rec(li, 'li'), 'li', 690, y, 330, H);
      link('a-qi', 'a-li', 'down', 'src');
      link('a-kcache', 'a-li', 'down', 'src', -40);
      link('a-li', 'a-topk', 'down', 'src');
    }

    if (attnKey === 'c4' || attnKey === 'c128') {
      y += 108;
      add('a-acmp', 'fusion', rec(attn, 'acmp'), attnKey, 230, y, 180, H);
      add('a-ckv', 'cache', rec(attn, 'ckv'), attnKey, 480, y, 180, H);
      link('a-h', 'a-acmp', 'skirt', 'card');
      link('a-acmp', 'a-ckv', 'right');
    }

    y += 116;
    add('a-sfa', 'op', rec(attn, 'sfa'), attnKey, 36, y, li ? 560 : 474, H);
    add('a-topk', 'tensor', li ? rec(li, 'topk') : rec(attn, 'topk'), li ? 'li' : attnKey, li ? 780 : 700, y, W, H);
    link('a-q', 'a-sfa', 'down', 'src');
    link('a-swa', 'a-sfa', 'down', 'src');
    link('a-topk', 'a-sfa', 'left');
    if (attnKey === 'c4' || attnKey === 'c128') link('a-ckv', 'a-sfa', 'down', 'src');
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
    link('n-post', 'm-h');
    y += 140;

    add('m-h', 'tensor', rec(mlp, 'h'), sec.mlp, cx(CX - 120, W), y, W, H);
    add('m-wg', 'weight', rec(mlp, 'wg'), sec.mlp, cx(CX + 120, W), y, W, H);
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
        if (n.id.indexOf('a-q') === 0 && li && (n.id === 'a-qr' || n.id === 'a-wq' || n.id === 'a-qli' || n.id === 'a-qirope' || n.id === 'a-qirot' || n.id === 'a-qi' || n.id === 'a-icmp' || n.id === 'a-kcache' || n.id === 'a-li' || n.id === 'a-topk')) {
          liIds.push(n.id);
        } else if (n.id === 'a-icmp' || n.id === 'a-kcache' || n.id === 'a-li' || n.id === 'a-topk' || n.id === 'a-wq' || n.id === 'a-qli' || n.id === 'a-qirope' || n.id === 'a-qirot' || n.id === 'a-qi' || n.id === 'a-qr') {
          liIds.push(n.id);
        } else {
          attnIds.push(n.id);
        }
      }
      if (n.id.indexOf('m-') === 0) mlpIds.push(n.id);
    });
    api.frame(['hc1'], 'mHC');
    api.frame(['hc2'], 'mHC');
    api.frame(attnIds, attn.label === 'C4' ? 'C4 Attention' : attn.label === 'C128' ? 'C128 Attention' : 'SWA Attention');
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
