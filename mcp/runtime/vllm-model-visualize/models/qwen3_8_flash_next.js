/* Qwen3.8-Flash-Next。文本架构 Qwen4Exp，vllm-ascend 的 AscendQwen4ExpForConditionalGeneration。
 * 48 层，12 ×（3 个 Gated DeltaNet + 1 个 Qwen Sparse Attention），每层后面都是 MoE。
 * 残差是 4 路 HyperConnection，不是 GemmaRMSNorm。L2（ple_layer_ids = [2]）先加 PLE。
 * MTP 和视觉塔不画。通信算子（allGather / reduceScatter）和单独的 DynamicQuant 不画。
 *
 * profile 取自 A2 单机 TP8 EP8：vllm_profile_20261124_single，
 * rank0 kernel_details.csv（20261124084556550）。层内能对上的用这份 Name；
 * Embedding / LM Head 只在 op_statistic 里出现的，用 OP Type。
 * 这份样本的 HyperConnection 是四次分开的 Triton 核，没有走 text_gated_residual。
 * QSA 的 qkv / indexer / o_proj 落 QuantBatchMatmulV3，GDN 和 HC 的线性落 MatMulV2。
 * 浏览器不解析 Python。
 */
(function (root) {
  var GDN = 'vllm_ascend/ops/gdn.py';
  var LN = 'vllm_ascend/ops/layernorm.py';
  var LIN = 'vllm_ascend/ops/linear.py';
  var DEV = 'vllm_ascend/device/device_op.py';
  var MROP = 'vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py';
  var ROPE = 'vllm_ascend/ops/rotary_embedding.py';
  var ACT = 'vllm_ascend/ops/activation.py';
  var VEMB = 'vllm_ascend/ops/vocab_parallel_embedding.py';
  var RUN = 'vllm_ascend/worker/model_runner_v1.py';
  var SAMP = 'vllm_ascend/sample/sampler.py';
  var ROUTER = 'vllm_ascend/ops/fused_moe/router/fused_topk_router.py';
  var EXP = 'vllm_ascend/ops/fused_moe/routed_experts.py';
  var MMLP = 'vllm_ascend/ops/fused_moe/moe_mlp.py';
  var SHARED = 'vllm_ascend/ops/fused_moe/shared_experts.py';
  var FMOE = 'vllm_ascend/ops/fused_moe/fused_moe.py';
  var HC = 'vllm_ascend/ops/triton/qwen4_exp/hc.py';
  var QSA = 'vllm_ascend/models/qwen4_exp/qsa.py';
  var LI = 'vllm_ascend/models/qwen4_exp/lightning_indexer.py';
  var GBSA = 'vllm_ascend/models/qwen4_exp/gbsa.py';
  var QSAT = 'vllm_ascend/ops/triton/qwen4_exp/qsa.py';
  var PLE = 'vllm_ascend/models/qwen4_exp/ple.py';
  var MODEL = 'vllm_ascend/models/qwen4_exp/model.py';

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

  var INSIDE = '这一步收在外面的融合核里，未融合时单独是这个算子。';

  var gdnNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', GDN, 'AscendGatedDeltaNetAttention.forward', 'hidden = 2560。gqa_interleaved_layout = false，不走 fused_qkvzba_split_reshape_cat。', 0, 0),
    node('wqkv', 'weight', 'in_proj_qkvz', '[hidden → qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'K 头 16×128，V 头 48×128。qkv 宽 10240，z 宽 6144，合起来 16384。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'torch.ops.vllm.unquantized_gemm。A2 样本落 MatMulV2，不是 QuantBatchMatmul。', 0, 1),
    node('mqkv', 'tensor', 'mixed_qkv', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention.forward', 'split 出的前半，宽 key_dim×2 + value_dim = 10240。', 0, 2),
    node('z', 'tensor', 'z', '[T, 48, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '输出门。output_gate_type = sigmoid，乘门收在后面的 RMSNormGated 里。', 1, 2),
    node('wba', 'weight', 'in_proj_ba', '[hidden → 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', 'b 和 a 各 48 维，合起来 96。', 1, 3),
    node('ba', 'op', 'F.linear', '[T, 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', '再 view 成 b、a。A2 样本落 MatMulV2。', 0, 3),
    node('a', 'tensor', 'a', '[T, 48]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成衰减 g。', 0, 4),
    node('b', 'tensor', 'b', '[T, 48]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成 beta。', 1, 4),
    node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '打包后的权重是 [4, conv_dim]。conv_dim = 10240，kernel 宽 linear_conv_kernel_dim = 4。', 2, 4),
    node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '按 V 头 48 逐元素用。A_log 是 fp32。', 3, 4),
    node('core', 'fusion', 'qwen_gdn_attention_core', 'core_attn_out, kv cache', GDN, 'AscendGatedDeltaNetAttention.forward', 'torch.ops.vllm.qwen_gdn_attention_core。一次调用收进 conv、gating、l2norm 和 recurrent，并按 slot 读写两份 kv cache。点开查看内部。', 0, 5),
    node('cout', 'tensor', 'core_attn_out', '[T, 48, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '', 0, 6),
    node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 conv 状态，self.kv_cache[0]。causal_conv1d_update 按 cache index 读写。', 1, 6),
    node('ssm', 'cache', 'kv cache', '[48, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 ssm 状态，self.kv_cache[1]。dtype 来自 mamba_ssm_dtype = float32。', 2, 6),
    node('wn', 'weight', 'norm', '[head_dim → head_dim]', LN, 'AscendRMSNormGated.forward_oot', 'RMSNormGated 的 gamma，head_v_dim = 128。门是 sigmoid。', 1, 12),
    node('rms', 'op', 'layer_norm_fwd_npu', '[T, 48, 128]', LN, 'AscendRMSNormGated.forward_oot', 'Triton 核 _layer_norm_fwd_1pass_kernel_npu。norm_before_gate，z 走 sigmoid，不再单列 Sigmoid。', 0, 13),
    node('gated', 'tensor', 'core_attn_out', '[T, value_dim]', GDN, 'AscendGatedDeltaNetAttention.forward', '把头拼回去，value_dim = 6144。', 0, 14),
    node('wo', 'weight', 'out_proj', '[value_dim → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 1, 14),
    node('o', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', 'A2 样本落 MatMulV2。TP 上的 reduceScatter 不画。', 0, 15),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', GDN, 'AscendGatedDeltaNetAttention.forward', '', 0, 16)
  ];
  var gdnEdges = [
    ['h', 'qkv'], ['wqkv', 'qkv'], ['qkv', 'mqkv'], ['qkv', 'z'],
    ['h', 'ba'], ['wba', 'ba'], ['ba', 'a'], ['ba', 'b'],
    ['mqkv', 'core'], ['a', 'core'], ['b', 'core'], ['wc', 'core'], ['wa', 'core'],
    ['core', 'cout'], ['core', 'cstate'], ['core', 'ssm'],
    ['cout', 'rms'], ['z', 'rms'], ['wn', 'rms'],
    ['rms', 'gated'], ['gated', 'o'], ['wo', 'o'], ['o', 'out']
  ];
  gdnNodes.filter(function (n) { return n.id === 'core'; })[0].inner = {
    nodes: [
      node('a', 'tensor', 'a', '[T, 48]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '', 0, 0),
      node('b', 'tensor', 'b', '[T, 48]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '', 1, 0),
      node('mqkv', 'tensor', 'mixed_qkv', '[T, qkv]', GDN, 'qwen_gdn_attention_core', '', 2, 0),
      node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '', 0, 1),
      node('gating', 'op', 'fused_gdn_gating', '[1, T, 48]', DEV, 'DeviceOperator.fused_gdn_gating', INSIDE + '核是 fused_gdn_gating_kernel。g = -exp(A_log) * softplus(a + dt_bias)，beta = sigmoid(b)。', 1, 1),
      node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '', 2, 1),
      node('conv', 'op', 'causal_conv1d_update', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 causal_conv1d_update，按 cache index 读写右边的 kv cache。prefill 换成 causal_conv1d_fn。', 3, 1),
      node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'causal_conv1d_update', '写入 self.kv_cache[0]。', 4, 1),
      node('g', 'tensor', 'g', '[1, T, 48]', DEV, 'DeviceOperator.fused_gdn_gating', 'fp32，小于等于 0。', 0, 2),
      node('beta', 'tensor', 'beta', '[1, T, 48]', DEV, 'DeviceOperator.fused_gdn_gating', '', 1, 2),
      node('q', 'tensor', 'q', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'rearrange 拆出来的，不是单独 kernel。', 2, 2),
      node('k', 'tensor', 'k', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', '', 3, 2),
      node('v', 'tensor', 'v', '[T, 48, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'V 不做 l2norm，直接进 recurrent。', 4, 2),
      node('l2q', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 q 调用一次。', 2, 3),
      node('l2k', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 k 再调用一次。', 3, 3),
      node('qn', 'tensor', 'q', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 2, 4),
      node('kn', 'tensor', 'k', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 3, 4),
      node('rec', 'op', 'recurrent_gated_delta_rule', '[T, 48, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 recurrent_gated_delta_rule。prefill 走 ChunkGatedDeltaRuleFwd，A2 样本里只有 36 次。', 2, 5),
      node('cout', 'tensor', 'core_attn_out', '[T, 48, 128]', GDN, 'qwen_gdn_attention_core', '', 2, 6),
      node('ssm', 'cache', 'kv cache', '[48, 128, 128]', GDN, 'recurrent_gated_delta_rule', '写入 self.kv_cache[1]。', 3, 6)
    ],
    edges: [
      ['a', 'gating'], ['b', 'gating'], ['wa', 'gating'],
      ['gating', 'g'], ['gating', 'beta'],
      ['mqkv', 'conv'], ['wc', 'conv'],
      ['conv', 'q'], ['conv', 'k'], ['conv', 'v'], ['conv', 'cstate'],
      ['q', 'l2q'], ['k', 'l2k'], ['l2q', 'qn'], ['l2k', 'kn'],
      ['qn', 'rec'],
      ['beta', 'rec', 'down', '', -35], ['g', 'rec', 'down', 'low', -70],
      ['kn', 'rec', 'down', '', 35], ['v', 'rec', 'down', 'low', 70],
      ['rec', 'cout'], ['rec', 'ssm']
    ]
  };

  var qsaNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', QSA, 'AscendQwen4ExpQSAAttention._run_qsa', 'hidden = 2560。Q 24 头，KV 2 头，head 256。', 0, 0),
    node('wqkv', 'weight', 'qkv_proj', '[hidden → 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', 'attn_output_gate 打开。Q 24×256 再乘 2，KV 2×256。合起来 13312。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', 'A2 样本在 DynamicQuant 之后落 QuantBatchMatmulV3。DynamicQuant 不单列。', 0, 1),
    node('fuse', 'fusion', 'triton_split_qkv_rmsnorm_mrope', 'q, k, v, gate', MROP, 'triton_split_qkv_rmsnorm_mrope', 'mrope_section [11, 11, 10]，partial_rotary_factor = 0.25，只旋转 64 维。一次 Triton 做完拆分、Q/K RMSNorm 和 MRoPE。点开查看未融合路径。', 0, 2),
    node('q', 'tensor', 'q', '[T, 24, 256]', QSA, 'AscendQwen4ExpQSAAttention._project_qkv_gate', '', 0, 3),
    node('k', 'tensor', 'k', '[T, 2, 256]', QSA, 'AscendQwen4ExpQSAAttention._project_qkv_gate', '', 1, 3),
    node('v', 'tensor', 'v', '[T, 2, 256]', QSA, 'AscendQwen4ExpQSAAttention._project_qkv_gate', '不进 RMSNorm，也不进 RoPE。', 2, 3),
    node('gate', 'tensor', 'gate', '[T, 24 × 256]', QSA, 'AscendQwen4ExpQSAAttention._project_qkv_gate', 'sigmoid 在稀疏注意力之后。', 3, 3),
    node('idx', 'fusion', 'qsa_indexer', 'topk_indices, kv cache', QSA, 'AscendQSAIndexer.forward', '压缩 4 个 token 为一块，LightningIndexerV2 选 512 块，再展开成最多 515 列。点开查看内部。', 0, 4),
    node('sel', 'tensor', 'topk_indices', '[T, 515]', LI, 'qsa_select_paged_tokens_lightning_v2', '512 个块加上最多 3 个未满块的尾 token。', 0, 5),
    node('ck', 'cache', 'kv cache', 'compressed key', QSAT, '_store_qsa_cache_rows', '压缩后的 indexer key，head 128。LightningIndexerV2 按页表读回来。', 1, 5),
    node('store', 'op', 'store_qsa_rows', 'kv cache', QSA, 'AscendQSAImpl.do_kv_cache_update', '主 K/V 按 slot 写入分页 cache。核是 _store_qsa_rows_kernel。', 0, 6),
    node('kv', 'cache', 'kv cache', 'k, v', QSA, 'AscendQSAImpl.do_kv_cache_update', 'generic_block_sparse_attention 按 block table 读回来。页大小 128。', 1, 6),
    node('gbsa', 'op', 'generic_block_sparse_attention', '[T, 24, 256]', GBSA, 'qsa_gbsa_attention', 'layout_q = TND，layout_kv = PA_BBND，softmax_scale = 256^-0.5。短序列样本里另有少量 FusedInferAttentionScore，主路径是这一核。', 0, 7),
    node('ao', 'tensor', 'attn_out', '[T, 24 × 256]', QSA, 'AscendQSAImpl.forward', '', 0, 8),
    node('sig', 'op', 'Sigmoid', '[T, 24 × 256]', QSA, 'AscendQwen4ExpQSAAttention.forward', 'torch.sigmoid(gate)。', 1, 8),
    node('mul', 'op', 'Mul', '[T, 24 × 256]', QSA, 'AscendQwen4ExpQSAAttention.forward', 'attn_output * gate。', 0, 9),
    node('gated', 'tensor', 'attn_out', '[T, 24 × 256]', QSA, 'AscendQwen4ExpQSAAttention.forward', '', 0, 10),
    node('wo', 'weight', 'o_proj', '[q_dim → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', 'q_dim = 24 × 256。A2 样本落 QuantBatchMatmulV3。', 1, 10),
    node('o', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 11),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', QSA, 'AscendQwen4ExpQSAAttention.forward', '', 0, 12)
  ];
  var qsaEdges = [
    ['h', 'qkv'], ['wqkv', 'qkv'], ['qkv', 'fuse'],
    ['fuse', 'q'], ['fuse', 'k'], ['fuse', 'v'], ['fuse', 'gate'],
    ['h', 'idx'], ['idx', 'sel'], ['idx', 'ck'],
    ['k', 'store'], ['v', 'store'], ['store', 'kv'],
    ['q', 'gbsa'], ['kv', 'gbsa'], ['sel', 'gbsa'], ['gbsa', 'ao'],
    ['gate', 'sig'], ['sig', 'mul'], ['ao', 'mul'],
    ['mul', 'gated'], ['gated', 'o'], ['wo', 'o'], ['o', 'out']
  ];
  qsaNodes.filter(function (n) { return n.id === 'fuse'; })[0].inner = {
    nodes: [
      node('qkv', 'tensor', 'qkv', '[T, 2×q + 2×kv]', MROP, 'triton_split_qkv_rmsnorm_mrope', '', 1, 0),
      node('wq', 'weight', 'q_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', 'gamma 按 head_dim 256 乘。融合核读的是 1 + weight。', 0, 1),
      node('qn', 'op', 'npu_gemma_rms_norm', '[T, 24, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', INSIDE + 'residual 为空。', 1, 1),
      node('wk', 'weight', 'k_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', '', 2, 1),
      node('kn', 'op', 'npu_gemma_rms_norm', '[T, 2, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', INSIDE, 3, 1),
      node('qnout', 'tensor', 'q', '[T, 24, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 1, 2),
      node('knout', 'tensor', 'k', '[T, 2, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 3, 2),
      node('rope', 'op', 'triton_mrope', '[T, heads, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', INSIDE + 'mrope_interleaved，section [11, 11, 10]，只旋转 64 维。', 1, 3),
      node('q', 'tensor', 'q', '[T, 24, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', '', 0, 4),
      node('k', 'tensor', 'k', '[T, 2, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', '', 2, 4),
      node('v', 'tensor', 'v', '[T, 2, 256]', MROP, 'triton_split_qkv_rmsnorm_mrope', '从 qkv 拆出来，没有自己的算子。', 1, 5),
      node('gate', 'tensor', 'gate', '[T, 24 × 256]', MROP, 'triton_split_qkv_rmsnorm_mrope', '从 q 的另一半拆出来，sigmoid 在融合核外面。', 3, 5)
    ],
    edges: [
      ['qkv', 'qn'], ['wq', 'qn'], ['qn', 'qnout'], ['qnout', 'rope'], ['rope', 'q'],
      ['qkv', 'kn'], ['wk', 'kn'], ['kn', 'knout'], ['knout', 'rope'], ['rope', 'k'],
      ['qkv', 'v'], ['qkv', 'gate']
    ]
  };
  qsaNodes.filter(function (n) { return n.id === 'idx'; })[0].inner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hidden]', QSA, 'AscendQSAIndexer.project_qk', '', 1, 0),
      node('widx', 'weight', 'index_qk_proj', '[hidden → idx_q + idx_k]', LIN, 'AscendUnquantizedLinearMethod.apply', '4 个 query 头加 1 个共享 key 头，头宽 128，合起来 640。', 2, 0),
      node('proj', 'op', 'F.linear', '[T, idx_q + idx_k]', LIN, 'AscendQSAIndexer.project_qk', INSIDE + 'A2 样本落 QuantBatchMatmulV3。', 1, 1),
      node('q', 'tensor', 'q', '[T, idx_h, 128]', QSA, 'AscendQSAIndexer.project_qk', '', 0, 2),
      node('k', 'tensor', 'k', '[T, 1, 128]', QSA, 'AscendQSAIndexer.project_qk', '原始 key 先入 cache，压缩发生在 RMSNorm 之前。', 2, 2),
      node('qn', 'op', 'triton_qsa_rmsnorm_mrope', '[T, idx_h, 128]', QSAT, 'triton_qsa_rmsnorm_mrope', INSIDE + 'query 的 RMSNorm 和前 64 维 RoPE。核是 _qsa_rmsnorm_mrope_kernel。', 0, 3),
      node('cmp', 'op', 'compress_qsa_groups', '[blocks, 1, 128]', QSA, 'AscendQSAIndexer._update_and_compress', INSIDE + '每 4 个 token 平均成一块。核是 _compress_qsa_groups_kernel。', 2, 3),
      node('kn', 'op', 'triton_qsa_rmsnorm_mrope', '[blocks, 1, 128]', QSAT, 'triton_qsa_rmsnorm_mrope', INSIDE + '压缩 key 再做 RMSNorm 和块起点的 RoPE。', 2, 4),
      node('raw', 'cache', 'kv cache', 'raw indexer key', QSAT, '_store_qsa_cache_rows', '未压缩的 indexer key。', 1, 4),
      node('ck', 'cache', 'kv cache', 'compressed key', QSAT, '_store_qsa_cache_rows', '压缩 key。', 3, 4),
      node('li', 'op', 'lightning_indexer', '[T, 515]', LI, 'qsa_select_paged_tokens_lightning_v2', INSIDE + 'torch.ops.cann_ops_transformer.lightning_indexer。同一次选择还起 LightningIndexerV2Metadata 和 _pack_qsa_group_indices_kernel。', 1, 5),
      node('sel', 'tensor', 'topk_indices', '[T, 515]', LI, 'qsa_select_paged_tokens_lightning_v2', '', 1, 6)
    ],
    edges: [
      ['h', 'proj'], ['widx', 'proj'], ['proj', 'q'], ['proj', 'k'],
      ['q', 'qn'], ['k', 'cmp'], ['k', 'raw'], ['cmp', 'kn'], ['kn', 'ck'],
      ['qn', 'li'], ['ck', 'li'], ['li', 'sel']
    ]
  };

  function hcInner(withCombine) {
    var nodes = [];
    var edges = [];
    function N(id, kind, name, shape, detail, col, row) {
      nodes.push(node(id, kind, name, shape, HC, withCombine ? 'GatedResidual.combine_and_mix' : 'GatedResidual.mix', detail, col, row));
    }
    N('h', 'tensor', 'hidden_states', '[T, hc × hidden]', '四路 residual，hc_count × hidden = 10240。', 0, 0);
    if (withCombine) {
      N('y', 'tensor', 'block_output', '[T, hidden]', '上一块还没写回的输出。', 1, 0);
      N('inj', 'tensor', 'injection', '[T, hc]', '上一块 mix 交出来的 4 个注入系数。', 2, 0);
    }
    nodes.push(node('wn', 'weight', 'hc_norm', '[hc × hidden → hc × hidden]', HC, 'GroupedGemmaRMSNorm', '每路单独做 Gemma RMSNorm，gamma 仍是 10240。调用时乘 1 + weight。', 3, 0));
    if (withCombine) {
      N('norm', 'op', 'hc_combine_norm', '[T, hc × hidden]', '按 injection 把 block_output 加进四路，再做分组 Gemma RMSNorm。核是 _hc_combine_norm_kernel。', 1, 1);
      edges.push(['h', 'norm'], ['y', 'norm'], ['inj', 'norm'], ['wn', 'norm']);
    } else {
      N('norm', 'op', 'grouped_gemma_rmsnorm', '[T, hc × hidden]', '没有待写回的块时只做分组 RMSNorm。核是 _grouped_gemma_rmsnorm_kernel。', 1, 1);
      edges.push(['h', 'norm'], ['wn', 'norm']);
    }
    N('xn', 'tensor', 'xn', '[T, hc × hidden]', '', 0, 2);
    nodes.push(node('wd', 'weight', 'down + inject', '[hc × hidden → lowrank + hc]', LIN, 'AscendUnquantizedLinearMethod.apply', 'lowrank 320 再加 4 维注入。A2 上这份权重保持 ND。', 2, 2));
    nodes.push(node('down', 'op', 'F.linear', '[T, lowrank + hc]', LIN, 'AscendUnquantizedLinearMethod.apply', 'A2 样本落 MatMulV2。前 320 维进 silu，后 4 维是下一次的 injection。', 1, 3));
    edges.push(['norm', 'xn'], ['xn', 'down'], ['wd', 'down']);
    N('low', 'tensor', 'lowrank', '[T, lowrank]', '', 0, 4);
    N('inj2', 'tensor', 'injection', '[T, hc]', '切出来留给下一次 combine。', 2, 4);
    edges.push(['down', 'low'], ['down', 'inj2']);
    N('silu', 'op', 'hc_silu', '[T, lowrank]', 'silu(lowrank / hc_count)。核是 _hc_silu_kernel。', 0, 5);
    edges.push(['low', 'silu']);
    N('t', 'tensor', 'lowrank', '[T, lowrank]', '', 0, 6);
    nodes.push(node('wu', 'weight', 'up', '[lowrank → hc × hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '320 → 10240。', 2, 6));
    nodes.push(node('up', 'op', 'F.linear', '[T, hc × hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', 'A2 样本落 MatMulV2。', 1, 7));
    edges.push(['silu', 't'], ['t', 'up'], ['wu', 'up']);
    N('gate', 'tensor', 'gate', '[T, hc × hidden]', '', 1, 8);
    N('gmix', 'op', 'hc_gate_mix', '[T, hidden]', 'sigmoid 门按路乘上 xn，再对 4 路取平均。核是 _hc_gate_mix_kernel。', 1, 9);
    edges.push(['up', 'gate'], ['xn', 'gmix'], ['gate', 'gmix']);
    N('x', 'tensor', 'block_input', '[T, hidden]', '进注意力或 MoE 的单流 hidden。', 1, 10);
    edges.push(['gmix', 'x']);
    return { nodes: nodes, edges: edges };
  }

  var hcNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hc × hidden]', HC, 'GatedResidual.combine_and_mix', '层间传递的四路 residual。', 0, 0),
    node('y', 'tensor', 'block_output', '[T, hidden]', HC, 'GatedResidual.combine_and_mix', '上一块还没写回的输出。', 1, 0),
    node('inj', 'tensor', 'injection', '[T, hc]', HC, 'GatedResidual.combine_and_mix', '上一块交出来的注入系数。', 2, 0),
    node('comb', 'op', 'hc_combine', '[T, hc × hidden]', HC, 'hc_combine', 'L2 在加 PLE 之前先把上一块 MoE 写回。核是 _hc_combine_kernel。其它层这一步收进 combine_and_mix。', 1, 1),
    node('cmix', 'fusion', 'combine_and_mix', 'block_input, injection', HC, 'GatedResidual.combine_and_mix', '先 combine 再 mix。A2 样本是 _hc_combine_norm、MatMulV2、_hc_silu、MatMulV2、_hc_gate_mix，没有合成一个 text_gated_residual。点开查看内部。', 1, 2),
    node('mix', 'fusion', 'mix', 'block_input, injection', HC, 'GatedResidual.mix', '没有待写回的块。L1 注意力前，以及 L2 在单独 combine 和 PLE 之后，走这条。点开查看内部。', 1, 3),
    node('x', 'tensor', 'block_input', '[T, hidden]', HC, 'hc_gate_mix', '四路平均之后的单流，送进 GDN、QSA 或 MoE。', 0, 4),
    node('r', 'tensor', 'hidden_states', '[T, hc × hidden]', HC, 'GatedResidual.combine_and_mix', '写回之后的四路 residual。本层 MoE 还没加进去。', 1, 4),
    node('inj2', 'tensor', 'injection', '[T, hc]', HC, 'GatedResidual.combine_and_mix', '这一次切出来的注入，留给下一次 combine。', 2, 4)
  ];
  var hcEdges = [
    ['h', 'comb'], ['y', 'comb'], ['inj', 'comb'],
    ['h', 'cmix'], ['y', 'cmix'], ['inj', 'cmix'],
    ['h', 'mix'],
    ['cmix', 'x'], ['cmix', 'r'], ['cmix', 'inj2'],
    ['mix', 'x'], ['mix', 'r'], ['mix', 'inj2']
  ];
  hcNodes.filter(function (n) { return n.id === 'cmix'; })[0].inner = hcInner(true);
  hcNodes.filter(function (n) { return n.id === 'mix'; })[0].inner = hcInner(false);

  var pleNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', 'L2 在 mix 之前的四路 residual。', 0, 0),
    node('ple', 'fusion', 'ple', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', 'n-gram 表查出 2560 维，再经 key/value 和空洞卷积加回四路。点开查看内部。', 0, 1),
    node('r', 'tensor', 'hidden_states', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', '加过 PLE 的四路 residual，接着做 mix。', 0, 2)
  ];
  var pleEdges = [['h', 'ple'], ['ple', 'r']];
  pleNodes.filter(function (n) { return n.id === 'ple'; })[0].inner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', '四路 residual，做 query。', 2, 0),
      node('ids', 'op', 'ple_ngram_ids', '[T, 16]', PLE, 'Qwen4ExpPLELayer.forward', 'bigram / trigram 的 16 个 hash 头。核是 _ple_ngram_ids_kernel。', 0, 0),
      node('look', 'op', 'lookup', '[T, hidden]', PLE, 'Qwen4ExpPLELayer.forward', 'FP8 n-gram 表，20M 量级词表按分片查。核是 _lookup。', 0, 1),
      node('e', 'tensor', 'ngram', '[T, hidden]', PLE, 'Qwen4ExpPLELayer.forward', '16 头 × 160，拼成 2560。', 0, 2),
      node('wk', 'weight', 'key', '[hidden → hc × hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 1, 3),
      node('kp', 'op', 'F.linear', '[T, hc × hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 3),
      node('kn', 'op', 'grouped_gemma_rmsnorm', '[T, hc × hidden]', HC, 'grouped_gemma_rmsnorm', 'key 侧分组 RMSNorm。核是 _grouped_gemma_rmsnorm_kernel。', 0, 4),
      node('wv', 'weight', 'value', '[hidden → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 1, 5),
      node('vp', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 5),
      node('qn', 'op', 'grouped_gemma_rmsnorm', '[T, hc × hidden]', HC, 'grouped_gemma_rmsnorm', '四路 residual 做 query。', 2, 4),
      node('gate', 'op', 'ple_gate', '[T, hidden]', PLE, 'Qwen4ExpPLELayer.forward', '按头点积再过门。核是 _ple_gate_kernel。', 1, 6),
      node('conv', 'op', 'ple_conv', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', '空洞 3、宽 4 的 depthwise conv 再 silu。decode 核是 _ple_conv_spec_kernel，prefill 是 _ple_conv_kernel。', 1, 7),
      node('r', 'tensor', 'hidden_states', '[T, hc × hidden]', PLE, 'Qwen4ExpPLELayer.forward', 'u + conv 加回四路 residual。', 1, 8)
    ],
    edges: [
      ['h', 'qn'],
      ['ids', 'look'], ['look', 'e'],
      ['e', 'kp'], ['wk', 'kp'], ['kp', 'kn'],
      ['e', 'vp'], ['wv', 'vp'],
      ['kn', 'gate'], ['qn', 'gate'], ['vp', 'gate'],
      ['gate', 'conv'], ['conv', 'r']
    ]
  };

  var moeNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', FMOE, 'AscendMoERunner._apply_router_linear', '512 个专家，每 token 10 个。hidden = 2560，moe_intermediate_size = 640。', 0, 0),
    node('wg', 'weight', 'gate.weight', '[hidden → experts]', LIN, 'AscendUnquantizedLinearMethod.apply', 'ReplicatedLinear，512 列。A2 样本落 MatMulV3。', 1, 0),
    node('gate', 'op', 'F.linear', '[T, 512]', FMOE, 'AscendMoERunner._apply_router_linear', '', 0, 1),
    node('logits', 'tensor', 'router_logits', '[T, 512]', FMOE, 'AscendMoERunner._apply_router_linear', '', 0, 2),
    node('topk', 'op', 'moe_gating_top_k', 'topk_ids, topk_weights', DEV, 'DeviceOperator.moe_gating_top_k', 'softmax 后 renormalize，k = 10。核是 MoeGatingTopK。', 0, 3),
    node('ids', 'tensor', 'topk_ids', '[T, 10]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 0, 4),
    node('wts', 'tensor', 'topk_weights', '[T, 10]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 1, 4),
    node('w1', 'weight', 'expert w13', '[hidden → 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'w13_weight。inter = 640。', 1, 5),
    node('gmm1', 'op', 'npu_grouped_matmul', '[n, inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'A2 样本把 routed 的 SwiGLU 收进 GroupedMatmulSwigluQuant，交出来直接是 inter 宽。MoeInitRoutingV3 不画。', 0, 5),
    node('act', 'tensor', 'expert_act', '[n, inter]', MMLP, '_unified_apply_activation', '', 0, 6),
    node('w2', 'weight', 'expert w2', '[inter → hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 1, 7),
    node('gmm2', 'op', 'npu_grouped_matmul', '[n, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '核是 GroupedMatmul。', 0, 7),
    node('unp', 'op', 'moe_token_unpermute', '[T, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '按 topk 把专家输出收回 token。核是 MoeTokenUnpermute。', 0, 8),
    node('routed', 'tensor', 'routed', '[T, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 0, 9),
    node('sh', 'tensor', 'hidden_states', '[T, hidden]', SHARED, 'AscendSharedExperts.part1', '同一个单流 hidden，送进 shared expert。', 2, 0),
    node('wgu', 'weight', 'shared gate_up', '[hidden → 2 × inter]', LIN, 'AscendUnquantizedLinearMethod.apply', 'shared_expert_intermediate_size = 640。', 3, 1),
    node('gu', 'op', 'F.linear', '[T, 2 × inter]', SHARED, 'AscendSharedExperts.part1', 'A2 样本落 MatMulV2。', 2, 1),
    node('sswiglu', 'op', 'npu_swiglu', '[T, inter]', ACT, 'AscendSiluAndMul.forward_oot', 'shared expert 的 SwiGlu 是单独一核。routed 的激活已经收进 gmm1。', 2, 2),
    node('smid', 'tensor', 'shared_act', '[T, inter]', SHARED, 'AscendSharedExperts.apply_activation', '', 2, 3),
    node('wd', 'weight', 'shared down', '[inter → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 3, 4),
    node('down', 'op', 'F.linear', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', '', 2, 4),
    node('swg', 'weight', 'shared_expert_gate', '[hidden → 1]', LIN, 'AscendUnquantizedLinearMethod.apply', '标量门。', 3, 5),
    node('gs', 'op', 'F.linear', '[T, 1]', SHARED, 'AscendSharedExperts.part2', '', 2, 5),
    node('ssig', 'op', 'Sigmoid', '[T, 1]', SHARED, 'AscendSharedExperts.part2', 'F.sigmoid(gate_out)。', 2, 6),
    node('smul', 'op', 'Mul', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', 'sigmoid 门乘 shared down 的输出。', 2, 7),
    node('shared', 'tensor', 'shared', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', '', 2, 8),
    node('add', 'op', '_foreach_add', '[T, hidden]', FMOE, 'AscendMoERunner.forward', 'torch._foreach_add，把 shared 加到 routed 上。', 0, 10),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', FMOE, 'AscendMoERunner.forward', '这一层 MoE 的输出。还没写回四路 residual，下一次 HyperConnection 才 combine。', 0, 11),
    node('res', 'tensor', 'hidden_states', '[T, hc × hidden]', HC, 'GatedResidual.combine_and_mix', '注意力已经写回的四路 residual。本层 MoE 还没加进去。', 1, 11)
  ];
  var moeEdges = [
    ['h', 'gate'], ['wg', 'gate'], ['gate', 'logits'], ['logits', 'topk'],
    ['topk', 'ids'], ['topk', 'wts'],
    ['h', 'gmm1'], ['ids', 'gmm1'], ['w1', 'gmm1'],
    ['gmm1', 'act'], ['act', 'gmm2'], ['w2', 'gmm2'],
    ['gmm2', 'unp'], ['unp', 'routed'],
    ['sh', 'gu'], ['wgu', 'gu'], ['gu', 'sswiglu'], ['sswiglu', 'smid'],
    ['smid', 'down'], ['wd', 'down'],
    ['sh', 'gs'], ['swg', 'gs'], ['gs', 'ssig'], ['ssig', 'smul'], ['down', 'smul'],
    ['smul', 'shared'], ['routed', 'add'], ['shared', 'add'], ['add', 'out']
  ];

  var PROF_MM = ['aclnnMatmul_MatMulCommon_MatMulV2'];
  var PROF_MM3 = ['aclnnMm_MatMulV3Common_MatMulV3'];
  var PROF_QMM = ['aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3'];
  var PROF_DELTA = [
    'aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule',
    'ChunkGatedDeltaRuleFwd'
  ];
  var PROF_SIG = ['aclnnSigmoid_SigmoidAiCore_Sigmoid'];
  var PROF_MUL = ['aclnnMul_MulAiCore_Mul'];
  function setProfile(list, id, profile) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) list[i].profile = profile;
  }

  setProfile(gdnNodes, 'qkv', PROF_MM);
  setProfile(gdnNodes, 'ba', PROF_MM);
  setProfile(gdnNodes, 'core', PROF_DELTA);
  setProfile(gdnNodes, 'rms', ['_layer_norm_fwd_1pass_kernel_npu']);
  setProfile(gdnNodes, 'o', PROF_MM);
  var gdnCore = gdnNodes.filter(function (n) { return n.id === 'core'; })[0].inner.nodes;
  setProfile(gdnCore, 'conv', ['CausalConv1d']);
  setProfile(gdnCore, 'gating', ['fused_gdn_gating_kernel']);
  setProfile(gdnCore, 'l2q', ['l2norm_fwd_kernel2']);
  setProfile(gdnCore, 'l2k', ['l2norm_fwd_kernel2']);
  setProfile(gdnCore, 'rec', PROF_DELTA);

  setProfile(qsaNodes, 'qkv', PROF_QMM);
  setProfile(qsaNodes, 'fuse', ['split_qkv_rmsnorm_mrope_kernel']);
  setProfile(qsaNodes, 'idx', ['LightningIndexerV2']);
  setProfile(qsaNodes, 'store', ['_store_qsa_rows_kernel']);
  setProfile(qsaNodes, 'gbsa', [
    '_prepare_qsa_gbsa_rows_kernel',
    'GenericBlockSparseAttentionMetadata',
    'GenericBlockSparseAttention'
  ]);
  setProfile(qsaNodes, 'sig', PROF_SIG);
  setProfile(qsaNodes, 'mul', PROF_MUL);
  setProfile(qsaNodes, 'o', PROF_QMM);
  var idxInner = qsaNodes.filter(function (n) { return n.id === 'idx'; })[0].inner.nodes;
  setProfile(idxInner, 'proj', PROF_QMM);
  setProfile(idxInner, 'qn', ['_qsa_rmsnorm_mrope_kernel']);
  setProfile(idxInner, 'cmp', ['_compress_qsa_groups_kernel']);
  setProfile(idxInner, 'kn', ['_qsa_rmsnorm_mrope_kernel']);
  setProfile(idxInner, 'li', [
    'LightningIndexerV2Metadata',
    'LightningIndexerV2',
    '_pack_qsa_group_indices_kernel'
  ]);

  var cmixInner = hcNodes.filter(function (n) { return n.id === 'cmix'; })[0].inner.nodes;
  var mixInner = hcNodes.filter(function (n) { return n.id === 'mix'; })[0].inner.nodes;
  setProfile(hcNodes, 'comb', ['_hc_combine_kernel']);
  setProfile(hcNodes, 'cmix', ['_hc_combine_norm_kernel']);
  setProfile(hcNodes, 'mix', ['_grouped_gemma_rmsnorm_kernel']);
  setProfile(cmixInner, 'norm', ['_hc_combine_norm_kernel']);
  setProfile(cmixInner, 'down', PROF_MM);
  setProfile(cmixInner, 'silu', ['_hc_silu_kernel']);
  setProfile(cmixInner, 'up', PROF_MM);
  setProfile(cmixInner, 'gmix', ['_hc_gate_mix_kernel']);
  setProfile(mixInner, 'norm', ['_grouped_gemma_rmsnorm_kernel']);
  setProfile(mixInner, 'down', PROF_MM);
  setProfile(mixInner, 'silu', ['_hc_silu_kernel']);
  setProfile(mixInner, 'up', PROF_MM);
  setProfile(mixInner, 'gmix', ['_hc_gate_mix_kernel']);

  var pleInner = pleNodes.filter(function (n) { return n.id === 'ple'; })[0].inner.nodes;
  setProfile(pleNodes, 'ple', ['_ple_ngram_ids_kernel']);
  setProfile(pleInner, 'ids', ['_ple_ngram_ids_kernel']);
  setProfile(pleInner, 'look', ['_lookup']);
  setProfile(pleInner, 'kp', PROF_MM);
  setProfile(pleInner, 'vp', PROF_MM);
  setProfile(pleInner, 'kn', ['_grouped_gemma_rmsnorm_kernel']);
  setProfile(pleInner, 'qn', ['_grouped_gemma_rmsnorm_kernel']);
  setProfile(pleInner, 'gate', ['_ple_gate_kernel']);
  setProfile(pleInner, 'conv', ['_ple_conv_spec_kernel', '_ple_conv_kernel']);

  setProfile(moeNodes, 'gate', PROF_MM3);
  setProfile(moeNodes, 'topk', ['MoeGatingTopK']);
  setProfile(moeNodes, 'gmm1', [
    'aclnnGroupedMatmulSwigluQuantWeightNZ_GroupedMatmulSwigluQuant_GroupedMatmulSwigluQuant'
  ]);
  setProfile(moeNodes, 'gmm2', ['aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul']);
  setProfile(moeNodes, 'unp', ['MoeTokenUnpermute']);
  setProfile(moeNodes, 'gu', PROF_MM);
  setProfile(moeNodes, 'down', PROF_MM);
  setProfile(moeNodes, 'gs', PROF_MM);
  setProfile(moeNodes, 'sswiglu', ['SwiGlu']);
  setProfile(moeNodes, 'ssig', PROF_SIG);
  setProfile(moeNodes, 'smul', PROF_MUL);
  setProfile(moeNodes, 'add', ['aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList']);

  var layers = [];
  for (var i = 0; i < 48; i++) {
    var qsa = i % 4 === 3;
    var ple = i === 1;
    layers.push({
      attn: qsa ? 'qsa' : 'gdn',
      mlp: 'moe',
      ple: ple,
      title: qsa ? 'QSA + MoE' : (ple ? 'GDN + PLE + MoE' : 'GDN + MoE')
    });
  }

  var graph = {
    source: '算子来自 vllm-ascend 的 Qwen3.8-Flash-Next 文本解码层，profile 对照 A2 vllm_profile_20261124_single。',
    remark: 'allGather、reduceScatter 和单独的 DynamicQuant 不画。MTP 和视觉塔不在这张语言模型图里。',
    shapeTerms: [
      { key: 'T', text: '这一步的 token 数。Prefill 是本步序列长度，decode 通常每个请求是 1。' },
      { key: 'hidden', text: 'hidden_size，Qwen3.8-Flash-Next 是 2560。' },
      { key: 'hc', text: 'HyperConnection 的路数，hc_count = 4。四路拼在一起是 10240。' },
      { key: 'lowrank', text: 'HyperConnection 的瓶颈宽度，hc_lowrank = 320。' },
      { key: 'qkv', text: 'GDN 的 mixed_qkv 宽度。key_dim × 2 + value_dim = 10240。' },
      { key: 'conv_dim', text: 'GDN 的 conv 状态宽度，等于 qkv 宽 10240。' },
      { key: 'v_heads', text: 'GDN 的 V 头数，48。' },
      { key: 'head_dim', text: '单头宽度。GDN 和 indexer 是 128，QSA 的 Q/K 是 256。' },
      { key: 'value_dim', text: 'GDN 拼回头后的 V 宽度，48 × 128 = 6144。' },
      { key: 'q_dim', text: 'QSA 的 Q 宽度，24 × 256 = 6144。' },
      { key: 'q', text: '从 qkv 拆出的 Q。QSA 是 24 × 256。' },
      { key: 'kv', text: '从 qkv 拆出的 K/V。QSA 各 2 个头。' },
      { key: 'heads', text: 'QSA 融合核里的头维，单头宽 256。' },
      { key: 'idx_h', text: 'indexer 的 query 头数，indexer_n_heads = 4。' },
      { key: 'idx_q', text: 'indexer query 宽度，4 × 128 = 512。' },
      { key: 'idx_k', text: 'indexer 共享 key 的宽度，128。' },
      { key: 'blocks', text: '压缩后的 indexer 块数。compress_ratio = 4，一块 4 个 token。' },
      { key: '515', text: 'indexer 交出来的列数。512 个块加上最多 3 个尾 token。' },
      { key: 'experts', text: '路由专家总数，num_experts = 512。' },
      { key: 'inter', text: '专家中间宽度，moe_intermediate_size = 640。shared expert 同样是 640。' },
      { key: 'n', text: '按专家派发之后的行数。一个 token 会复制到它选中的每个专家上。' },
      { key: 'vocab', text: '词表大小，vocab_size = 248320。' },
      { key: '16', text: 'GDN 的 query / key 头数，也是 PLE 的 hash 头数。' },
      { key: '24', text: 'QSA 的 query 头数。' },
      { key: '48', text: 'GDN 的 V 头数，也是 ssm 状态的第一维。' },
      { key: '128', text: 'GDN 和 indexer 的 head_dim。' },
      { key: '256', text: 'QSA 的 head_dim。' },
      { key: '10', text: '每个 token 选中的专家数，num_experts_per_tok = 10。' },
      { key: '512', text: '路由专家总数。' }
    ],
    bookends: {
      head: [{ id: 'embed', label: 'Embedding' }],
      tail: [
        { id: 'fnorm', label: 'Final Mixer' },
        { id: 'lmhead', label: 'LM Head' }
      ]
    },
    sections: [
      {
        label: 'GDN · 35 层',
        title: 'Gated DeltaNet + MoE',
        from: 0,
        to: 2,
        note: 'L1、L3、L5–L7、…、L45–L47。每四层的前三层。L1 注意力前没有待写回的块，是 mix；从 L3 起是 combine_and_mix。L2 另见 PLE。',
        attn: 'gdn',
        mlp: 'moe'
      },
      {
        label: 'L2 · PLE',
        title: 'Gated DeltaNet + PLE + MoE',
        from: 1,
        to: 1,
        note: '仅 L2。ple_layer_ids = [2]。先把 L1 的 MoE 写回，再加上 n-gram，然后 mix 进 GDN。',
        attn: 'gdn',
        mlp: 'moe',
        ple: true
      },
      {
        label: 'QSA · 12 层',
        title: 'Qwen Sparse Attention + MoE',
        from: 3,
        to: 3,
        note: 'L4、L8、…、L48。full_attention_interval = 4。',
        attn: 'qsa',
        mlp: 'moe'
      }
    ],
    layers: layers,
    modules: {
      gdn: {
        label: 'GDN',
        title: 'Gated DeltaNet',
        summary: '投影之后一次 qwen_gdn_attention_core。conv、gating、l2norm、recurrent 在融合内部。两张 kv cache 是 conv 状态和 ssm 状态。',
        nodes: gdnNodes,
        edges: gdnEdges
      },
      qsa: {
        label: 'QSA',
        title: 'Qwen Sparse Attention',
        summary: '拆分和 MRoPE 收成 triton_split_qkv_rmsnorm_mrope。indexer 选块，主注意力是 generic_block_sparse_attention。',
        nodes: qsaNodes,
        edges: qsaEdges
      },
      hc: {
        label: 'HC',
        title: 'HyperConnection',
        summary: '四路 residual。combine_and_mix 先写回上一块，再做低秩门控，平均成单流。',
        nodes: hcNodes,
        edges: hcEdges
      },
      ple: {
        label: 'PLE',
        title: 'N-gram Embedding',
        summary: '只在 L2。hash 出 16 个头，查 n-gram 表后加回四路 residual。',
        nodes: pleNodes,
        edges: pleEdges
      },
      moe: {
        label: 'MoE',
        title: 'Softmax TopK + Shared Expert',
        summary: '512 选 10，再加一个中间维 640 的 shared expert。routed 的 SwiGLU 收在 GroupedMatmulSwigluQuant 里。',
        nodes: moeNodes,
        edges: moeEdges
      },
      embed: {
        label: 'Embedding',
        title: 'Embedding',
        summary: '词表 248320。查表之后复制到 4 路，作为第 1 层的 residual。',
        nodes: [
          node('idx', 'op', 'Index', '[T]', RUN, 'torch.index_select', '前处理。从 batch 的 token 表里取出本步 id。', 0, 0),
          node('ids', 'tensor', 'input_ids', '[T]', VEMB, 'AscendVocabParallelEmbedding.forward', '', 0, 1),
          node('ge', 'op', 'GreaterEqual', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '词表切分时的范围掩码。单卡整表不做这一步。', 0, 2),
          node('lt', 'op', 'Less', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 3),
          node('land', 'op', 'LogicalAnd', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 4),
          node('sub', 'op', 'Sub', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 5),
          node('mul', 'op', 'Mul', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 6),
          node('ew', 'weight', 'embed_tokens', '[vocab → hidden]', VEMB, 'AscendVocabParallelEmbedding', '', 1, 7),
          node('emb', 'op', 'GatherV2', '[T, hidden]', VEMB, 'UnquantizedEmbeddingMethod.embedding', 'F.embedding。', 0, 7),
          node('eh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendVocabParallelEmbedding.forward', '', 0, 8),
          node('r', 'tensor', 'hidden_states', '[T, hc × hidden]', MODEL, 'Qwen4ExpModel.forward', '同一份 embedding 复制到 hc_count = 4 路，作为第 1 层的 residual。', 0, 9)
        ],
        edges: [
          ['idx', 'ids'], ['ids', 'ge'], ['ge', 'lt'], ['lt', 'land'], ['land', 'sub'], ['sub', 'mul'],
          ['mul', 'emb'], ['ew', 'emb'], ['emb', 'eh'], ['eh', 'r']
        ]
      },
      fnorm: {
        label: 'Final Mixer',
        title: 'Final Mixer',
        summary: '没有单独的 Final Norm。最后一层 MoE 由 hyper_connection_mixer.combine_and_mix 写回，送进 LM Head 的是平均后的单流。',
        nodes: [
          node('nh', 'tensor', 'L48 hidden_states', '[T, hc × hidden]', HC, 'GatedResidual.combine_and_mix', '最后一层注意力写回之后的四路 residual。', 0, 0),
          node('ny', 'tensor', 'L48 MoE', '[T, hidden]', HC, 'GatedResidual.combine_and_mix', '最后一层 MoE 的输出，还没写回。', 1, 0),
          node('nj', 'tensor', 'injection', '[T, hc]', HC, 'GatedResidual.combine_and_mix', '', 2, 0),
          node('mix', 'fusion', 'combine_and_mix', '[T, hidden]', HC, 'GatedResidual.combine_and_mix', 'model.hyper_connection_mixer。内部和层里的 combine_and_mix 相同。', 1, 1),
          node('no', 'tensor', 'hidden_states', '[T, hidden]', MODEL, 'Qwen4ExpModel.forward', '平均后的单流，送进 LM Head。四路状态留给 MTP，不画。', 1, 2)
        ],
        edges: [
          ['nh', 'mix'], ['ny', 'mix'], ['nj', 'mix'], ['mix', 'no']
        ]
      },
      lmhead: {
        label: 'LM Head',
        title: 'LM Head',
        summary: '词表 248320。未量化时是 F.linear，greedy 再做一次 ArgMax。',
        nodes: [
          node('lh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendLogitsProcessor._apply_head', '', 0, 0),
          node('lw', 'weight', 'lm_head', '[hidden → vocab]', VEMB, 'ParallelLMHead', '', 1, 0),
          node('lg', 'op', 'F.linear', '[T, vocab]', VEMB, 'AscendLogitsProcessor._apply_head', 'A2 样本的大 GEMM 落 MatMulV2。', 0, 1),
          node('lo', 'tensor', 'logits', '[T, vocab]', VEMB, 'AscendLogitsProcessor._get_logits', '', 0, 2),
          node('am', 'op', 'ArgMaxV2', '[T]', SAMP, 'AscendSampler.greedy_sample', 'logits.argmax。', 0, 3),
          node('tok', 'tensor', 'next_token', '[T]', SAMP, 'AscendSampler.greedy_sample', '', 0, 4)
        ],
        edges: [
          ['lh', 'lg'], ['lw', 'lg'], ['lg', 'lo'], ['lo', 'am'], ['am', 'tok']
        ]
      }
    }
  };
  graph.modules.fnorm.nodes.filter(function (n) { return n.id === 'mix'; })[0].inner = hcInner(true);

  graph.layout = function (sec, api) {
    var mods = this.modules;
    var attn = mods[sec.attn];
    var moe = mods.moe;
    var hc = mods.hc;
    var ple = mods.ple;
    var W = 150;
    var H = 62;
    var CX = 280;
    var add = api.add;
    var link = api.link;

    function rec(mod, id) {
      if (!mod) return null;
      for (var i = 0; i < mod.nodes.length; i++) if (mod.nodes[i].id === id) return mod.nodes[i];
      return null;
    }
    function cx(center, w) { return center - w / 2; }
    var y = 8;
    function row(h) {
      var yy = y;
      y += h || 108;
      return yy;
    }

    var yy = row();
    add('c1-h', 'tensor', rec(hc, 'h'), 'hc', 24, yy, W, H);
    add('c1-y', 'tensor', rec(hc, 'y'), 'hc', 200, yy, W, H);
    add('c1-inj', 'tensor', rec(hc, 'inj'), 'hc', 376, yy, W, H);
    if (sec.ple) {
      link('c1-h', 'c1-comb');
      link('c1-y', 'c1-comb');
      link('c1-inj', 'c1-comb');
      yy = row();
      add('c1-comb', 'op', rec(hc, 'comb'), 'hc', cx(CX, 200), yy, 200, H);
      link('c1-comb', 'c1-mid');
      yy = row();
      add('c1-mid', 'tensor', rec(hc, 'r'), 'hc', cx(CX, W), yy, W, H);
      link('c1-mid', 'p-ple');
      yy = row();
      add('p-ple', 'fusion', rec(ple, 'ple'), 'ple', cx(CX, 220), yy, 220, H);
      link('p-ple', 'c1-ple');
      yy = row();
      add('c1-ple', 'tensor', rec(ple, 'r'), 'ple', cx(CX, W), yy, W, H);
      link('c1-ple', 'c1-mix');
      yy = row();
      add('c1-mix', 'fusion', rec(hc, 'mix'), 'hc', cx(CX, 240), yy, 240, H);
    } else {
      link('c1-h', 'c1-mix');
      link('c1-y', 'c1-mix');
      link('c1-inj', 'c1-mix');
      yy = row();
      add('c1-mix', 'fusion', rec(hc, 'cmix'), 'hc', cx(CX, 280), yy, 280, H);
    }
    link('c1-mix', 'c1-x', 'down', '', -90);
    link('c1-mix', 'c1-r');
    link('c1-mix', 'c1-inj2', 'down', '', 90);
    yy = row();
    add('c1-x', 'tensor', rec(hc, 'x'), 'hc', 36, yy, W, H);
    add('c1-r', 'tensor', rec(hc, 'r'), 'hc', 206, yy, W, H);
    add('c1-inj2', 'tensor', rec(hc, 'inj2'), 'hc', 376, yy, W, H);
    link('c1-x', 'a-h');

    yy = row();
    add('a-h', 'tensor', rec(attn, 'h'), sec.attn, cx(CX - 120, W), yy, W, H);
    add('a-wqkv', 'weight', rec(attn, 'wqkv'), sec.attn, cx(CX + 120, W), yy, W, H);
    link('a-h', 'a-qkv');
    link('a-wqkv', 'a-qkv');
    yy = row();
    add('a-qkv', 'op', rec(attn, 'qkv'), sec.attn, cx(CX, 180), yy, 180, H);

    if (sec.attn === 'gdn') {
      link('a-qkv', 'a-mqkv');
      link('a-qkv', 'a-z', 'down', '', 70);
      yy = row();
      add('a-mqkv', 'tensor', rec(attn, 'mqkv'), 'gdn', cx(CX - 120, W), yy, W, H);
      add('a-z', 'tensor', rec(attn, 'z'), 'gdn', 848, yy, W, H);
      yy = row();
      add('a-h2', 'tensor', rec(attn, 'h'), 'gdn', cx(CX - 120, W), yy, W, H);
      add('a-wba', 'weight', rec(attn, 'wba'), 'gdn', cx(CX + 120, W), yy, W, H);
      link('a-h2', 'a-ba');
      link('a-wba', 'a-ba');
      yy = row();
      add('a-ba', 'op', rec(attn, 'ba'), 'gdn', cx(CX, 180), yy, 180, H);
      link('a-ba', 'a-a');
      link('a-ba', 'a-b');
      yy = row();
      add('a-a', 'tensor', rec(attn, 'a'), 'gdn', 24, yy, W, H);
      add('a-b', 'tensor', rec(attn, 'b'), 'gdn', 184, yy, W, H);
      add('a-wc', 'weight', rec(attn, 'wc'), 'gdn', 344, yy, W, H);
      add('a-wa', 'weight', rec(attn, 'wa'), 'gdn', 504, yy, W, H);
      link('a-mqkv', 'a-core', 'skirt', 'gutter');
      link('a-a', 'a-core');
      link('a-b', 'a-core');
      link('a-wc', 'a-core');
      link('a-wa', 'a-core', 'down', '', 80);
      yy = row();
      add('a-core', 'fusion', rec(attn, 'core'), 'gdn', cx(CX, 280), yy, 280, H);
      link('a-core', 'a-cout', 'down', '', -100);
      link('a-core', 'a-cstate');
      link('a-core', 'a-ssm', 'down', '', 100);
      yy = row();
      add('a-cout', 'tensor', rec(attn, 'cout'), 'gdn', 36, yy, W, H);
      add('a-cstate', 'cache', rec(attn, 'cstate'), 'gdn', 198, yy, W, H);
      add('a-ssm', 'cache', rec(attn, 'ssm'), 'gdn', 360, yy, W, H);
      add('a-wn', 'weight', rec(attn, 'wn'), 'gdn', 520, yy, W, H);
      link('a-cout', 'a-rms');
      link('a-wn', 'a-rms');
      link('a-z', 'a-rms', 'skirt', 'right');
      yy = row();
      add('a-rms', 'op', rec(attn, 'rms'), 'gdn', cx(CX, 220), yy, 220, H);
      link('a-rms', 'a-gated');
      yy = row();
      add('a-gated', 'tensor', rec(attn, 'gated'), 'gdn', cx(CX - 120, W), yy, W, H);
      add('a-wo', 'weight', rec(attn, 'wo'), 'gdn', cx(CX + 120, W), yy, W, H);
      link('a-gated', 'a-o');
      link('a-wo', 'a-o');
      yy = row();
      add('a-o', 'op', rec(attn, 'o'), 'gdn', cx(CX, 180), yy, 180, H);
    } else {
      link('a-qkv', 'a-fuse');
      yy = row();
      add('a-fuse', 'fusion', rec(attn, 'fuse'), 'qsa', cx(CX, 320), yy, 320, H);
      link('a-fuse', 'a-q', 'down', '', -120);
      link('a-fuse', 'a-k', 'down', '', -40);
      link('a-fuse', 'a-v', 'down', '', 40);
      link('a-fuse', 'a-gate', 'right');
      yy = row();
      add('a-q', 'tensor', rec(attn, 'q'), 'qsa', 36, yy, W, H);
      add('a-k', 'tensor', rec(attn, 'k'), 'qsa', 198, yy, W, H);
      add('a-v', 'tensor', rec(attn, 'v'), 'qsa', 360, yy, W, H);
      add('a-gate', 'tensor', rec(attn, 'gate'), 'qsa', 848, yy, W, H);
      link('a-h', 'a-idx', 'skirt', 'left');
      yy = row();
      add('a-idx', 'fusion', rec(attn, 'idx'), 'qsa', cx(CX, 260), yy, 260, H);
      link('a-idx', 'a-sel', 'down', '', -70);
      link('a-idx', 'a-ck', 'down', '', 70);
      yy = row();
      add('a-sel', 'tensor', rec(attn, 'sel'), 'qsa', 36, yy, W, H);
      add('a-ck', 'cache', rec(attn, 'ck'), 'qsa', 360, yy, W, H);
      link('a-k', 'a-store');
      link('a-v', 'a-store');
      yy = row();
      add('a-store', 'op', rec(attn, 'store'), 'qsa', cx(CX + 40, 220), yy, 220, H);
      link('a-store', 'a-kv');
      yy = row();
      add('a-kv', 'cache', rec(attn, 'kv'), 'qsa', 360, yy, W, H);
      link('a-q', 'a-gbsa', 'skirt', 'card');
      link('a-kv', 'a-gbsa');
      link('a-sel', 'a-gbsa', 'skirt', 'card');
      yy = row();
      add('a-gbsa', 'op', rec(attn, 'gbsa'), 'qsa', 36, yy, 474, H);
      link('a-gbsa', 'a-ao');
      yy = row();
      add('a-ao', 'tensor', rec(attn, 'ao'), 'qsa', cx(CX - 80, W), yy, W, H);
      add('a-sig', 'op', rec(attn, 'sig'), 'qsa', 848, yy, W, H);
      link('a-gate', 'a-sig');
      link('a-ao', 'a-mul');
      link('a-sig', 'a-mul', 'left');
      yy = row();
      add('a-mul', 'op', rec(attn, 'mul'), 'qsa', cx(CX, 160), yy, 160, H);
      link('a-mul', 'a-gated');
      yy = row();
      add('a-gated', 'tensor', rec(attn, 'gated'), 'qsa', cx(CX - 120, W), yy, W, H);
      add('a-wo', 'weight', rec(attn, 'wo'), 'qsa', cx(CX + 120, W), yy, W, H);
      link('a-gated', 'a-o');
      link('a-wo', 'a-o');
      yy = row();
      add('a-o', 'op', rec(attn, 'o'), 'qsa', cx(CX, 180), yy, 180, H);
    }

    link('a-o', 'c2-mix');
    link('c1-r', 'c2-mix', 'skirt', 'card');
    link('c1-inj2', 'c2-mix', 'skirt', 'right');
    yy = row();
    add('c2-mix', 'fusion', rec(hc, 'cmix'), 'hc', cx(CX, 280), yy, 280, H);
    link('c2-mix', 'c2-x', 'down', '', -70);
    link('c2-mix', 'c2-r', 'down', '', 70);
    yy = row();
    add('c2-x', 'tensor', rec(hc, 'x'), 'hc', cx(CX - 100, W), yy, W, H);
    add('c2-r', 'tensor', rec(hc, 'r'), 'hc', cx(CX + 100, W), yy, W, H);
    link('c2-x', 'm-h', 'down', 'low');
    link('c2-x', 's-h', 'right');

    yy = row(132);
    var yMoe = yy;
    add('m-h', 'tensor', rec(moe, 'h'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-wg', 'weight', rec(moe, 'wg'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-h', 'm-gate');
    link('m-wg', 'm-gate');
    yy = row();
    add('m-gate', 'op', rec(moe, 'gate'), 'moe', cx(CX, 180), yy, 180, H);
    link('m-gate', 'm-logits');
    yy = row();
    add('m-logits', 'tensor', rec(moe, 'logits'), 'moe', cx(CX, W), yy, W, H);
    link('m-logits', 'm-topk');
    yy = row();
    add('m-topk', 'op', rec(moe, 'topk'), 'moe', cx(CX, 210), yy, 210, H);
    link('m-topk', 'm-ids');
    link('m-topk', 'm-wts');
    yy = row();
    add('m-ids', 'tensor', rec(moe, 'ids'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-wts', 'tensor', rec(moe, 'wts'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-ids', 'm-gmm1', 'skirt', 'card');
    yy = row();
    add('m-h2', 'tensor', rec(moe, 'h'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-w1', 'weight', rec(moe, 'w1'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-h2', 'm-gmm1');
    link('m-w1', 'm-gmm1');
    yy = row();
    add('m-gmm1', 'op', rec(moe, 'gmm1'), 'moe', cx(CX, 240), yy, 240, H);
    link('m-gmm1', 'm-act');
    yy = row();
    add('m-act', 'tensor', rec(moe, 'act'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-w2', 'weight', rec(moe, 'w2'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-act', 'm-gmm2');
    link('m-w2', 'm-gmm2');
    yy = row();
    add('m-gmm2', 'op', rec(moe, 'gmm2'), 'moe', cx(CX, 220), yy, 220, H);
    link('m-gmm2', 'm-unp');
    yy = row();
    add('m-unp', 'op', rec(moe, 'unp'), 'moe', cx(CX, 220), yy, 220, H);
    link('m-unp', 'm-routed');
    yy = row();
    add('m-routed', 'tensor', rec(moe, 'routed'), 'moe', cx(CX, W), yy, W, H);

    var yS = yMoe;
    function srow() {
      var sy = yS;
      yS += 108;
      return sy;
    }
    var sy = srow();
    add('s-h', 'tensor', rec(moe, 'sh'), 'moe', 620, sy, W, H);
    link('s-h', 's-gu');
    link('s-h', 's-gs', 'skirt', 'card');
    sy = srow();
    add('s-wgu', 'weight', rec(moe, 'wgu'), 'moe', 820, sy, W, H);
    link('s-wgu', 's-gu');
    sy = srow();
    add('s-gu', 'op', rec(moe, 'gu'), 'moe', 620, sy, 180, H);
    link('s-gu', 's-swiglu');
    sy = srow();
    add('s-swiglu', 'op', rec(moe, 'sswiglu'), 'moe', 620, sy, 160, H);
    link('s-swiglu', 's-mid');
    sy = srow();
    add('s-mid', 'tensor', rec(moe, 'smid'), 'moe', 620, sy, W, H);
    add('s-wd', 'weight', rec(moe, 'wd'), 'moe', 820, sy, W, H);
    link('s-mid', 's-down');
    link('s-wd', 's-down');
    sy = srow();
    add('s-down', 'op', rec(moe, 'down'), 'moe', 620, sy, 180, H);
    link('s-down', 's-mul');
    sy = srow();
    add('s-swg', 'weight', rec(moe, 'swg'), 'moe', 820, sy, W, H);
    link('s-swg', 's-gs');
    sy = srow();
    add('s-gs', 'op', rec(moe, 'gs'), 'moe', 820, sy, 140, H);
    link('s-gs', 's-sig');
    sy = srow();
    add('s-sig', 'op', rec(moe, 'ssig'), 'moe', 820, sy, 140, H);
    link('s-sig', 's-mul', 'left');
    sy = srow();
    add('s-mul', 'op', rec(moe, 'smul'), 'moe', 620, sy, 160, H);
    link('s-mul', 's-shared');
    sy = srow();
    add('s-shared', 'tensor', rec(moe, 'shared'), 'moe', 620, sy, W, H);

    y = Math.max(y, yS);
    yy = row();
    add('m-add', 'op', rec(moe, 'add'), 'moe', cx(CX + 40, 200), yy, 200, H);
    link('m-routed', 'm-add', 'skirt', 'card');
    link('s-shared', 'm-add', 'left');
    link('m-add', 'm-out');
    yy = row();
    add('m-out', 'tensor', rec(moe, 'out'), 'moe', cx(CX, W), yy, W, H);
    add('m-res', 'tensor', rec(moe, 'res'), 'moe', 36, yy, W, H);
    y += H + 28;

    var c1Ids = [];
    var c2Ids = [];
    var pleIds = [];
    var attnIds = [];
    var moeIds = [];
    var sharedIds = [];
    api.scene.nodes.forEach(function (n) {
      if (n.id.indexOf('c1-') === 0) c1Ids.push(n.id);
      else if (n.id.indexOf('c2-') === 0) c2Ids.push(n.id);
      else if (n.id.indexOf('p-') === 0) pleIds.push(n.id);
      else if (n.id.indexOf('a-') === 0) attnIds.push(n.id);
      else if (n.id.indexOf('s-') === 0) sharedIds.push(n.id);
      else if (n.id.indexOf('m-') === 0 && n.id !== 'm-out' && n.id !== 'm-res' && n.id !== 'm-add') moeIds.push(n.id);
    });
    api.frame(c1Ids, sec.ple ? 'HyperConnection · combine' : 'HyperConnection');
    if (pleIds.length) api.frame(pleIds, 'PLE · 仅 L2');
    api.frame(attnIds, sec.attn === 'gdn' ? 'Gated DeltaNet' : 'Qwen Sparse Attention');
    api.frame(c2Ids, 'HyperConnection');
    api.frame(moeIds, 'Routed MoE');
    api.frame(sharedIds, 'Shared Expert');
    api.residual('c2-r', 'm-res', 'top');
    api.scene.width = 1040;
    api.scene.height = y;
    return api.scene;
  };

  setProfile(graph.modules.embed.nodes, 'idx', ['aclnnIndex_IndexAiCore_Index']);
  setProfile(graph.modules.embed.nodes, 'ge', ['GreaterEqual']);
  setProfile(graph.modules.embed.nodes, 'lt', ['Less']);
  setProfile(graph.modules.embed.nodes, 'land', ['LogicalAnd']);
  setProfile(graph.modules.embed.nodes, 'sub', ['Sub']);
  setProfile(graph.modules.embed.nodes, 'mul', PROF_MUL);
  setProfile(graph.modules.embed.nodes, 'emb', ['GatherV2']);
  setProfile(graph.modules.fnorm.nodes, 'mix', ['_hc_combine_norm_kernel']);
  var fnormInner = graph.modules.fnorm.nodes.filter(function (n) { return n.id === 'mix'; })[0].inner.nodes;
  setProfile(fnormInner, 'norm', ['_hc_combine_norm_kernel']);
  setProfile(fnormInner, 'down', PROF_MM);
  setProfile(fnormInner, 'silu', ['_hc_silu_kernel']);
  setProfile(fnormInner, 'up', PROF_MM);
  setProfile(fnormInner, 'gmix', ['_hc_gate_mix_kernel']);
  setProfile(graph.modules.lmhead.nodes, 'lg', PROF_MM);
  setProfile(graph.modules.lmhead.nodes, 'am', ['ArgMaxV2']);

  var models = root.PAE_VLLM_MODELS || (root.PAE_VLLM_MODELS = []);
  models.push({
    id: 'qwen3_8_flash_next',
    label: 'Qwen3.8-Flash-Next',
    versions: [{ id: 'A2-20261124', graph: 'main' }],
    graphs: { main: graph }
  });
})(typeof window !== 'undefined' ? window : globalThis);
