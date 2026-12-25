/* Qwen3.5/3.6-35B-A3B。对照 vllm-ascend v0.30.0rc2（v0.18.0rc1 起支持）。
 * 架构 Qwen3_5MoeForConditionalGeneration，文本配置 model_type = qwen3_5_moe_text，两代 35B 完全同构。
 * 40 层，每四层是 3 个 Gated DeltaNet + 1 个 Gated Attention，MLP 全是 MoE。
 * 装上的补丁：Qwen3NextAttention.forward = AscendQwen3NextAttention.forward，
 * QwenGatedDeltaNetAttention.forward / _forward_core = AscendGatedDeltaNetAttention。
 * 文本 rope_parameters 带 mrope_section，全注意力走 triton_split_qkv_rmsnorm_mrope。
 * 官方 config 没有 quantization_config，Linear 走 unquantized_gemm → F.linear；样本是 MX 量化部署，落 QuantBatchMatmulV3。
 * hidden 2048，词表 248320。mtp_num_hidden_layers = 1 的 MTP 层和视觉塔都不画。
 * 浏览器不解析 Python。
 */
(function (root) {
  var GDN = 'vllm_ascend/ops/gdn.py';
  var PATCH = 'vllm_ascend/patch/worker/patch_qwen3_5.py';
  var LN = 'vllm_ascend/ops/layernorm.py';
  var LIN = 'vllm_ascend/ops/linear.py';
  var ATT = 'vllm_ascend/attention/attention_v1.py';
  var DEV = 'vllm_ascend/device/device_op.py';
  var MROP = 'vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py';
  var ROPE = 'vllm_ascend/ops/rotary_embedding.py';
  var ROUTER = 'vllm_ascend/ops/fused_moe/router/fused_topk_router.py';
  var EXP = 'vllm_ascend/ops/fused_moe/routed_experts.py';
  var MMLP = 'vllm_ascend/ops/fused_moe/moe_mlp.py';
  var SHARED = 'vllm_ascend/ops/fused_moe/shared_experts.py';
  var FMOE = 'vllm_ascend/ops/fused_moe/fused_moe.py';
  var ACT = 'vllm_ascend/ops/activation.py';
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

  var INSIDE = '这一步收在外面的融合核里，未融合时单独是这个算子。';
  var gdnNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', GDN, 'AscendGatedDeltaNetAttention.forward', 'hidden = 2048。gqa_interleaved_layout = false，不走 fused_qkvzba_split_reshape_cat。', 0, 0),
    node('wqkv', 'weight', 'in_proj_qkvz', '[hidden → qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'K 头 16×128，V 头 32×128。qkv 宽 8192，z 宽 4096，合起来 12288。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'torch.ops.vllm.unquantized_gemm。W8A8 检查点才会换成 npu_quant_matmul，官方 BF16 配置不是这条。', 0, 1),
    node('mqkv', 'tensor', 'mixed_qkv', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention.forward', 'split 出的前半，宽 key_dim×2 + value_dim = 8192。', 0, 2),
    node('z', 'tensor', 'z', '[T, 32, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', 'split 出的输出门，留给后面的 RMSNormGated。V 头 32，head 128。', 1, 2),
    node('wba', 'weight', 'in_proj_ba', '[hidden → 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', 'b 和 a 各 32 维，合起来 64。', 1, 3),
    node('ba', 'op', 'F.linear', '[T, 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', '再 view 成 b、a。不是单独的 kernel。', 0, 3),
    node('a', 'tensor', 'a', '[T, 32]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成衰减 g。', 0, 4),
    node('b', 'tensor', 'b', '[T, 32]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成 beta。', 1, 4),
    node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '打包后的权重是 [4, conv_dim]。conv_dim = 8192，kernel 宽 linear_conv_kernel_dim = 4。', 2, 4),
    node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '按 V 头 32 逐元素用。A_log 是 fp32。', 3, 4),
    node('core', 'fusion', 'qwen_gdn_attention_core', 'core_attn_out, kv cache', GDN, 'AscendGatedDeltaNetAttention.forward', 'torch.ops.vllm.qwen_gdn_attention_core。一次调用收进 conv、gating、l2norm 和 recurrent，并按 slot 读写两份 kv cache。点开查看内部。', 0, 5),
    node('cout', 'tensor', 'core_attn_out', '[T, 32, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '', 0, 6),
    node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 conv 状态，self.kv_cache[0]。causal_conv1d_update 按 cache index 读写，下一次 decode 从这里读。', 1, 6),
    node('ssm', 'cache', 'kv cache', '[32, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 ssm 状态，self.kv_cache[1]。recurrent 按 state index 读写。dtype 来自 mamba_ssm_dtype = float32。', 2, 6),
    node('wn', 'weight', 'norm', '[head_dim → head_dim]', LN, 'AscendRMSNormGated.forward_oot', 'RMSNormGated 的 gamma，head_v_dim = 128。默认 activation 是 silu。', 1, 12),
    node('rms', 'op', 'layer_norm_fwd_npu', '[T, 32, 128]', LN, 'AscendRMSNormGated.forward_oot', 'Triton 核 _layer_norm_fwd_1pass_kernel_npu。norm_before_gate，z 走 silu。', 0, 13),
    node('gated', 'tensor', 'core_attn_out', '[T, value_dim]', GDN, 'AscendGatedDeltaNetAttention.forward', '把头拼回去，value_dim = 4096。', 0, 14),
    node('wo', 'weight', 'out_proj', '[value_dim → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 1, 14),
    node('o', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 15),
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
      node('mqkv', 'tensor', 'mixed_qkv', '[T, qkv]', GDN, 'qwen_gdn_attention_core', '', 0, 0),
      node('a', 'tensor', 'a', '[T, 32]', GDN, 'qwen_gdn_attention_core', '', 2, 0),
      node('b', 'tensor', 'b', '[T, 32]', GDN, 'qwen_gdn_attention_core', '', 3, 0),
      node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '', 0, 1),
      node('conv', 'op', 'causal_conv1d_update', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 fla_npu.ops.ascendc.causal_conv1d_update，按 cache index 读写下面的 kv cache。prefill 换成 causal_conv1d_fn。', 1, 1),
      node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '', 2, 1),
      node('gating', 'op', 'fused_gdn_gating', '[1, T, 32]', DEV, 'DeviceOperator.fused_gdn_gating', INSIDE + '一次 Triton 启动，核是 fused_gdn_gating_kernel。g = -exp(A_log) * softplus(a + dt_bias)，beta = sigmoid(b)。', 3, 1),
      node('q', 'tensor', 'q', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'rearrange 拆出来的，不是单独 kernel。', 0, 2),
      node('k', 'tensor', 'k', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', '', 1, 2),
      node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'causal_conv1d_update', '写入 self.kv_cache[0]。k 不做这份 cache，conv 状态是 mixed_qkv 的滑窗。', 2, 2),
      node('g', 'tensor', 'g', '[1, T, 32]', DEV, 'DeviceOperator.fused_gdn_gating', 'fp32，小于等于 0。', 3, 2),
      node('l2q', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 q 调用一次。', 0, 3),
      node('l2k', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 k 再调用一次。', 1, 3),
      node('v', 'tensor', 'v', '[T, 32, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'V 不做 l2norm，直接进 recurrent。', 2, 3),
      node('beta', 'tensor', 'beta', '[1, T, 32]', DEV, 'DeviceOperator.fused_gdn_gating', '', 3, 3),
      node('qn', 'tensor', 'q', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 0, 4),
      node('kn', 'tensor', 'k', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 1, 4),
      node('rec', 'op', 'recurrent_gated_delta_rule', '[T, 32, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 fla_npu.ops.ascendc.recurrent_gated_delta_rule，按 state index 读写下面的 kv cache。prefill 在 npu_chunk_gated_delta_rule 探针通过时走它，否则走 chunk_gated_delta_rule。', 1, 5),
      node('cout', 'tensor', 'core_attn_out', '[T, 32, 128]', GDN, 'qwen_gdn_attention_core', '', 0, 6),
      node('ssm', 'cache', 'kv cache', '[32, 128, 128]', GDN, 'recurrent_gated_delta_rule', '写入 self.kv_cache[1]。下一次 decode 从这里读。', 2, 6)
    ],
    edges: [
      ['mqkv', 'conv'], ['wc', 'conv'], ['conv', 'q'], ['conv', 'k'], ['conv', 'cstate'], ['conv', 'v'],
      ['a', 'gating'], ['b', 'gating'], ['wa', 'gating'], ['gating', 'g'], ['gating', 'beta'],
      ['q', 'l2q'], ['k', 'l2k'], ['l2q', 'qn'], ['l2k', 'kn'],
      ['qn', 'rec'], ['kn', 'rec'], ['v', 'rec'], ['g', 'rec'], ['beta', 'rec'],
      ['rec', 'cout'], ['rec', 'ssm']
    ]
  };

  var fullNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', PATCH, 'AscendQwen3NextAttention.forward', '', 0, 0),
    node('wqkv', 'weight', 'qkv_proj', '[hidden → 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', 'attn_output_gate 打开。Q 16×256 再乘 2，KV 2×256。合起来 9216。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 1),
    node('fuse', 'fusion', 'triton_split_qkv_rmsnorm_mrope', 'q, k, v, gate', MROP, 'triton_split_qkv_rmsnorm_mrope', 'model_type 含 qwen3_5，且 rotary 有 mrope_section [11, 11, 10]。一次 Triton 启动做完拆分、Q/K RMSNorm 和 MRoPE。gate 还没做 sigmoid。点开查看未融合路径。', 0, 2),
    node('q', 'tensor', 'q', '[T, 16, 256]', PATCH, 'AscendQwen3NextAttention.forward', '只旋转前 64 维，partial_rotary_factor = 0.25。', 0, 3),
    node('k', 'tensor', 'k', '[T, 2, 256]', PATCH, 'AscendQwen3NextAttention.forward', '', 1, 3),
    node('v', 'tensor', 'v', '[T, 2, 256]', PATCH, 'AscendQwen3NextAttention.forward', '不进 RMSNorm，也不进 RoPE。', 2, 3),
    node('gate', 'tensor', 'gate', '[T, 16 × 256]', PATCH, 'AscendQwen3NextAttention.forward', '融合核交出来的是 sigmoid 之前的门。', 3, 3),
    node('cacheop', 'op', 'npu_scatter_pa_kv_cache', 'kv cache', DEV, 'DeviceOperator.reshape_and_cache', 'torch_npu.npu_scatter_pa_kv_cache，cache_mode = Norm。写 K 和 V。', 0, 4),
    node('kv', 'cache', 'kv cache', 'k, v', ATT, 'AscendAttentionBackendImpl.reshape_and_cache', 'npu_scatter_pa_kv_cache 按 slot 写入的分页 KV。npu_fused_infer_attention_score 按 block table 读回来。', 1, 4),
    node('fia', 'op', 'npu_fused_infer_attention_score', '[T, 16, 256]', DEV, 'DeviceOperator.npu_fused_infer_attention_score', '默认 AscendAttentionBackend。input_layout = TND。', 0, 5),
    node('ao', 'tensor', 'attn_out', '[T, 16 × 256]', ATT, 'AscendAttentionBackendImpl.forward', '', 0, 6),
    node('sig', 'op', 'Sigmoid', '[T, 16 × 256]', PATCH, 'AscendQwen3NextAttention.forward', 'torch.sigmoid(gate)。', 1, 6),
    node('mul', 'op', 'Mul', '[T, 16 × 256]', PATCH, 'AscendQwen3NextAttention.forward', 'attn_output * gate。', 0, 7),
    node('gated', 'tensor', 'attn_out', '[T, 16 × 256]', PATCH, 'AscendQwen3NextAttention.forward', '', 0, 8),
    node('wo', 'weight', 'o_proj', '[q_dim → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', 'q_dim = 16 × 256。', 1, 8),
    node('o', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 9),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', PATCH, 'AscendQwen3NextAttention.forward', '', 0, 10)
  ];
  var fullEdges = [
    ['h', 'qkv'], ['wqkv', 'qkv'], ['qkv', 'fuse'],
    ['fuse', 'q'], ['fuse', 'k'], ['fuse', 'v'], ['fuse', 'gate'],
    ['k', 'cacheop'], ['v', 'cacheop'], ['cacheop', 'kv'],
    ['q', 'fia'], ['kv', 'fia'], ['fia', 'ao'],
    ['gate', 'sig'], ['sig', 'mul'], ['ao', 'mul'],
    ['mul', 'gated'], ['gated', 'o'], ['wo', 'o'], ['o', 'out']
  ];
  fullNodes.filter(function (n) { return n.id === 'fuse'; })[0].inner = {
    nodes: [
      node('qkv', 'tensor', 'qkv', '[T, 2×q + 2×kv]', MROP, 'triton_split_qkv_rmsnorm_mrope', '', 1, 0),
      node('wq', 'weight', 'q_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', 'gamma 按 head_dim 256 乘。融合核读的是 1 + weight 这一路的 q_weight。', 0, 1),
      node('qn', 'op', 'npu_gemma_rms_norm', '[T, 16, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', INSIDE + 'residual 为空，走 DeviceOperator.npu_gemma_rms_norm。', 1, 1),
      node('wk', 'weight', 'k_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', '', 2, 1),
      node('kn', 'op', 'npu_gemma_rms_norm', '[T, 2, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', INSIDE, 3, 1),
      node('qnout', 'tensor', 'q', '[T, 16, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 1, 2),
      node('knout', 'tensor', 'k', '[T, 2, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 3, 2),
      node('rope', 'op', 'triton_mrope', '[T, heads, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', INSIDE + 'mrope_interleaved，section [11, 11, 10]，只旋转 64 维。', 1, 3),
      node('q', 'tensor', 'q', '[T, 16, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', '', 0, 4),
      node('k', 'tensor', 'k', '[T, 2, 256]', ROPE, 'AscendMRotaryEmbedding.forward_triton', '', 2, 4),
      node('v', 'tensor', 'v', '[T, 2, 256]', MROP, 'triton_split_qkv_rmsnorm_mrope', '从 qkv 拆出来，没有自己的算子。', 1, 5),
      node('gate', 'tensor', 'gate', '[T, 16 × 256]', MROP, 'triton_split_qkv_rmsnorm_mrope', '从 q 的另一半拆出来，sigmoid 在融合核外面。', 3, 5)
    ],
    edges: [
      ['qkv', 'qn'], ['wq', 'qn'], ['qn', 'qnout'], ['qnout', 'rope'], ['rope', 'q'],
      ['qkv', 'kn'], ['wk', 'kn'], ['kn', 'knout'], ['knout', 'rope'], ['rope', 'k'],
      ['qkv', 'v'], ['qkv', 'gate']
    ]
  };

  var moeNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', FMOE, 'AscendMoERunner._apply_router_linear', '256 个专家，每 token 8 个。moe_intermediate_size = 512。', 0, 0),
    node('wg', 'weight', 'gate.weight', '[hidden → experts]', LIN, 'AscendUnquantizedLinearMethod.apply', 'ReplicatedLinear，256 列。', 1, 0),
    node('gate', 'op', 'F.linear', '[T, 256]', FMOE, 'AscendMoERunner._apply_router_linear', 'gate(hidden)。没有 weight_fp32 时走注册的 Linear。', 0, 1),
    node('logits', 'tensor', 'router_logits', '[T, 256]', FMOE, 'AscendMoERunner._apply_router_linear', '', 0, 2),
    node('topk', 'op', 'moe_gating_top_k', 'topk_ids, topk_weights', DEV, 'DeviceOperator.moe_gating_top_k', 'softmax，norm_type = 0，renorm = 1，k = 8。A5 的同名入口是 torch_npu.npu_moe_gating_top_k。', 0, 3),
    node('ids', 'tensor', 'topk_ids', '[T, 8]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 0, 4),
    node('wts', 'tensor', 'topk_weights', '[T, 8]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 1, 4),
    node('w1', 'weight', 'expert w13', '[hidden → 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'w13_weight。inter = 512。', 1, 5),
    node('gmm1', 'op', 'npu_grouped_matmul', '[n, 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'dispatch 之后的第一段 GEMM。通信算子不画。这份 MX 样本把 SwiGlu 一起收进 GroupedMatmulSwigluQuantV2，交出来直接是 inter 宽。', 0, 5),
    node('up', 'tensor', 'gate_up', '[n, 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', '', 0, 6),
    node('swiglu', 'op', 'npu_swiglu', '[n, inter]', MMLP, '_unified_apply_activation', 'hidden_act = silu。收进 gmm1 时不再单独出现，单独出现时落 SwiGlu。', 0, 7),
    node('act', 'tensor', 'expert_act', '[n, inter]', MMLP, '_unified_apply_activation', '', 0, 8),
    node('w2', 'weight', 'expert w2', '[inter → hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 1, 9),
    node('gmm2', 'op', 'npu_grouped_matmul', '[n, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 0, 9),
    node('routed', 'tensor', 'routed', '[T, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '按 topk 收回 token 之后的 routed 输出。', 0, 10),
    node('sh', 'tensor', 'hidden_states', '[T, hidden]', SHARED, 'AscendSharedExperts.part1', '同一个 post-attn hidden，送进 shared expert。', 2, 0),
    node('wgu', 'weight', 'shared gate_up', '[hidden → 2 × inter]', LIN, 'AscendUnquantizedLinearMethod.apply', 'shared_expert_intermediate_size = 512。', 3, 1),
    node('gu', 'op', 'F.linear', '[T, 2 × inter]', SHARED, 'AscendSharedExperts.part1', '', 2, 1),
    node('sswiglu', 'op', 'npu_swiglu', '[T, inter]', ACT, 'AscendSiluAndMul.forward_oot', '', 2, 2),
    node('smid', 'tensor', 'shared_act', '[T, inter]', SHARED, 'AscendSharedExperts.apply_activation', '', 2, 3),
    node('wd', 'weight', 'shared down', '[inter → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 3, 4),
    node('down', 'op', 'F.linear', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', '', 2, 4),
    node('swg', 'weight', 'shared_expert_gate', '[hidden → 1]', LIN, 'AscendUnquantizedLinearMethod.apply', '标量门，权重保持 ND。', 3, 5),
    node('gs', 'op', 'F.linear', '[T, 1]', SHARED, 'AscendSharedExperts.part2', '', 2, 5),
    node('ssig', 'op', 'Sigmoid', '[T, 1]', SHARED, 'AscendSharedExperts.part2', 'F.sigmoid(gate_out)。', 2, 6),
    node('smul', 'op', 'Mul', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', 'sigmoid 门乘 shared down 的输出。', 2, 7),
    node('shared', 'tensor', 'shared', '[T, hidden]', SHARED, 'AscendSharedExperts.part2', '', 2, 8),
    node('add', 'op', '_foreach_add', '[T, hidden]', FMOE, 'AscendMoERunner.forward', 'torch._foreach_add，把 shared 加到 routed 上。', 0, 11),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', FMOE, 'AscendMoERunner.forward', '这一层 MLP 的输出。还没加回 residual。', 0, 12),
    node('res', 'tensor', 'residual', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '注意力之后那次 norm 交出来的 residual。本层 MLP 还没加进去。', 1, 12)
  ];
  var moeEdges = [
    ['h', 'gate'], ['wg', 'gate'], ['gate', 'logits'], ['logits', 'topk'],
    ['topk', 'ids'], ['topk', 'wts'],
    ['h', 'gmm1'], ['ids', 'gmm1'], ['w1', 'gmm1'],
    ['gmm1', 'up'], ['up', 'swiglu'], ['swiglu', 'act'],
    ['act', 'gmm2'], ['w2', 'gmm2'], ['gmm2', 'routed'],
    ['sh', 'gu'], ['wgu', 'gu'], ['gu', 'sswiglu'], ['sswiglu', 'smid'],
    ['smid', 'down'], ['wd', 'down'],
    ['sh', 'gs'], ['swg', 'gs'], ['gs', 'ssig'], ['ssig', 'smul'], ['down', 'smul'],
    ['smul', 'shared'], ['routed', 'add'], ['shared', 'add'], ['add', 'out']
  ];

  // profile 是 kernel_details.csv 的 Name，按 vllm-ascend 里这次调用实际落到的核填写。
  // 卡片 name 仍是代码里的算子名。落点来自 35B 自己的 profiling：
  // profilling-qwen36-35b-128k2k-con6 / dp0_pp0_tp0_dcp0_ep0_rank0_550200_20261106133518152_ascend_pt，
  // 单卡（tp=0，所以没有 HCCL）、128K 输入 / 2K 输出、并发 6，480,574 条 kernel 记录 / 90 个算子。
  // 这份样本是 MX 量化部署（官方 BF16 config 不量化）：Linear 落 QuantBatchMatmulV3，权重是 NZ 带 MX scale；
  // 激活量化由 DynamicMxQuant / AddRmsNormDynamicMxQuant 完成，按 README 不单列卡片。
  // LM Head 和 shared expert 的标量门仍是未量化的 MatMulV3（词表 248320 整表），路由 gate 是 MatMulWeightNz。
  // MoE 的 gmm1 和 SwiGlu 在这份样本里收在 GroupedMatmulSwigluQuantV2 一个核里，gmm2 是 GroupedMatmulWeightNz。
  // GDN 的 prefill 走 ChunkGatedDeltaRuleFwd 的三个核，decode 走 RecurrentGatedDeltaRule。
  // 一个节点对应多个设备核时写成数组（prefill / decode 两条路）。
  // dp0_pp0_tp3_dcp0_ep3_rank3_22618_20260513152333082 这份 profiling 的 Name 写在最前，上面的名字保留。
  // 这份走 MatMulV2、AddRmsNormBias、MoeGatingTopK、GroupedMatmulV5；
  // GDN 主流是 fused_sigmoid_gating_delta_rule_update_kernel，conv 是 _causal_conv1d_update_kernel_npu_tiled。
  var PROF_QMM = [
    'aclnnMatmul_MatMulCommon_MatMulV2',
    'aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3'
  ];
  var PROF_MM = ['aclnnMatmul_MatMulV3Common_MatMulV3'];
  var PROF_GATE = ['aclnnMatmulWeightNz_MatMulV3Common_MatMulV3'];
  var PROF_GMM1 = [
    'aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul',
    'aclnnGroupedMatmulSwigluQuantWeightNzV2_GroupedMatmulSwigluQuantV2_GroupedMatmulSwigluQuantV2'
  ];
  var PROF_GMM2 = [
    'aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul',
    'aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul'
  ];
  var PROF_CHUNK = [
    'chunk_gated_delta_rule_fwd_kernel_h_blockdim64',
    'chunk_fwd_kernel_o',
    'aclnnChunkGatedDeltaRuleFwd_ChunkGatedDeltaRuleFwdPrepare_ChunkGatedDeltaRuleFwdPrepare',
    'aclnnChunkGatedDeltaRuleFwd_ChunkFwdH_ChunkFwdH',
    'aclnnChunkGatedDeltaRuleFwd_ChunkFwdO_ChunkFwdO'
  ];
  var PROF_DELTA = [
    'fused_sigmoid_gating_delta_rule_update_kernel',
    'aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule'
  ].concat(PROF_CHUNK);
  var PROF_SIG = ['aclnnSigmoid_SigmoidAiCore_Sigmoid'];
  var PROF_ADDRMS = [
    'AddRmsNormBias',
    'aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm',
    'aclnnAddRmsNormDynamicMxQuant_AddRmsNormDynamicMxQuant_AddRmsNormDynamicMxQuant',
    'aclnnRmsNormDynamicMxQuant_RmsNormDynamicMxQuant_RmsNormDynamicMxQuant'
  ];
  function setProfile(list, id, profile) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) list[i].profile = profile;
  }

  // GDN 层。
  setProfile(gdnNodes, 'qkv', PROF_QMM);
  setProfile(gdnNodes, 'ba', PROF_QMM);
  setProfile(gdnNodes, 'core', PROF_DELTA);
  setProfile(gdnNodes, 'rms', ['_layer_norm_fwd_1pass_kernel_npu_0', '_layer_norm_fwd_1pass_kernel_npu']);
  setProfile(gdnNodes, 'o', PROF_QMM);
  var gdnCore = gdnNodes.filter(function (n) { return n.id === 'core'; })[0].inner.nodes;
  setProfile(gdnCore, 'conv', ['_causal_conv1d_update_kernel_npu_tiled', 'CausalConv1d']);
  setProfile(gdnCore, 'gating', ['fused_gdn_gating_kernel']);
  setProfile(gdnCore, 'l2q', ['l2norm_fwd_kernel2_loop', 'l2norm_fwd_kernel2']);
  setProfile(gdnCore, 'l2k', ['l2norm_fwd_kernel2_loop', 'l2norm_fwd_kernel2']);
  setProfile(gdnCore, 'rec', PROF_DELTA);

  // Full Attention 层。fuse 内部的 qn/kn/rope 是未融合路径的假想节点，实际收在
  // split_qkv_rmsnorm_mrope_kernel 一个核里，不单独标。
  setProfile(fullNodes, 'qkv', PROF_QMM);
  setProfile(fullNodes, 'fuse', ['split_qkv_rmsnorm_mrope_kernel_0', 'split_qkv_rmsnorm_mrope_kernel']);
  setProfile(fullNodes, 'cacheop', ['ReshapeAndCacheNdKernel', 'aclnnScatterPaKvCache_ScatterPaKvCache_ScatterPaKvCache']);
  setProfile(fullNodes, 'fia', ['FusedInferAttentionScore']);
  setProfile(fullNodes, 'sig', PROF_SIG);
  setProfile(fullNodes, 'mul', ['aclnnMul_MulAiCore_Mul']);
  setProfile(fullNodes, 'o', PROF_QMM);

  // MoE。routed 专家在 MX 样本里 gmm1 连 SwiGlu 一起做一个核，routed 的激活没有单独的核，不标；
  // shared expert 的激活单独落 SwiGlu，标量门没量化，落普通 MatMulV3。
  setProfile(moeNodes, 'gate', PROF_GATE);
  setProfile(moeNodes, 'topk', ['MoeGatingTopK', 'aclnnMoeGatingTopK_MoeGatingTopK_MoeGatingTopK']);
  setProfile(moeNodes, 'gmm1', PROF_GMM1);
  setProfile(moeNodes, 'gmm2', PROF_GMM2);
  setProfile(moeNodes, 'gu', PROF_QMM);
  setProfile(moeNodes, 'down', PROF_QMM);
  setProfile(moeNodes, 'gs', PROF_MM);
  setProfile(moeNodes, 'swiglu', ['SwiGlu']);
  setProfile(moeNodes, 'sswiglu', ['SwiGlu']);
  setProfile(moeNodes, 'ssig', PROF_SIG);
  setProfile(moeNodes, 'smul', ['aclnnMul_MulAiCore_Mul']);
  setProfile(moeNodes, 'add', ['aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList']);

  var layers = [];
  for (var i = 0; i < 40; i++) {
    var full = i % 4 === 3;
    layers.push({
      attn: full ? 'full' : 'gdn',
      mlp: 'moe',
      title: full ? 'Full Attention + MoE' : 'GDN + MoE'
    });
  }

  var graph = {
    source: '算子来自 vllm-ascend v0.30.0rc2 的 Qwen3.5/3.6-35B-A3B 文本解码层，两代同构。',
    shapeTerms: [
      { key: 'T', text: '这一步的 token 数。Prefill 是本步序列长度，decode 通常每个请求是 1。' },
      { key: 'hidden', text: 'hidden_size，Qwen3.5/3.6-35B-A3B 是 2048。' },
      { key: 'qkv', text: 'GDN 的 mixed_qkv 宽度。key_dim × 2 + value_dim = 8192。' },
      { key: 'z', text: 'GDN 的输出门 z 的宽度，等于 value_dim = 4096。' },
      { key: 'conv_dim', text: 'GDN 的 conv 状态宽度，等于 qkv 宽 8192。' },
      { key: 'v_heads', text: 'GDN 的 V 头数，value 32 个头。' },
      { key: 'head_dim', text: '注意力单头宽度。GDN 是 128，Full 的 Q/K 是 256。' },
      { key: 'value_dim', text: 'GDN 拼回头后的 V 宽度，32 × 128 = 4096。' },
      { key: 'q_dim', text: 'Full 层的 Q 宽度，16 × 256 = 4096。' },
      { key: 'q', text: 'Full 层从 qkv 拆出的 Q 那一半。' },
      { key: 'kv', text: 'Full 层从 qkv 拆出的 K/V，各 2 个头。' },
      { key: 'heads', text: 'fuse 内部写的头维度，Full 层 Q/K 单头宽 256。' },
      { key: 'experts', text: '路由专家总数，n_routed_experts = 256。' },
      { key: 'inter', text: '专家 FFN 的中间宽度，moe_intermediate_size = 512。' },
      { key: 'n', text: '按专家派发之后的行数。一个 token 会复制到它选中的每个专家上，所以通常大于 T。' },
      { key: 'vocab', text: '词表大小，vocab_size = 248320。' },
      { key: '16', text: 'GDN / Full 的 query 头数。' },
      { key: '32', text: 'GDN 的 V 头数，也是 ssm 状态的第一维。' },
      { key: '128', text: 'GDN 的 head_dim。' },
      { key: '256', text: 'Full 层的 head_dim，也是路由专家总数 256。' },
      { key: '8', text: '每个 token 选中的专家数，num_experts_per_tok = 8。' }
    ],
    bookends: {
      head: [{ id: 'embed', label: 'Embedding' }],
      tail: [
        { id: 'fnorm', label: 'Final Norm' },
        { id: 'lmhead', label: 'LM Head' }
      ]
    },
    sections: [
      {
        label: 'GDN · 30 层',
        title: 'Gated DeltaNet + MoE',
        from: 0,
        to: 2,
        note: 'L1–L3、L5–L7、…、L37–L39。每四层的前三层，层与层同构。',
        attn: 'gdn',
        mlp: 'moe'
      },
      {
        label: 'Full · 10 层',
        title: 'Gated Attention + MoE',
        from: 3,
        to: 3,
        note: 'L4、L8、…、L40。full_attention_interval = 4。',
        attn: 'full',
        mlp: 'moe'
      }
    ],
    layers: layers,
    modules: {
      gdn: {
        label: 'GDN',
        title: 'Gated DeltaNet',
        summary: '投影之后一次 qwen_gdn_attention_core。conv、gating、l2norm、recurrent 在融合内部。两张 kv cache 是这次调用写入的 conv 状态和 ssm 状态。',
        nodes: gdnNodes,
        edges: gdnEdges
      },
      full: {
        label: 'Attn',
        title: 'Gated Attention',
        summary: 'Qwen3.5 的 MRoPE 全注意力。拆分、Q/K RMSNorm 和 MRoPE 收成一次 triton_split_qkv_rmsnorm_mrope。',
        nodes: fullNodes,
        edges: fullEdges
      },
      moe: {
        label: 'MoE',
        title: 'Softmax TopK + Shared Expert',
        summary: '256 选 8，再加一个中间维 512 的 shared expert。BF16 走 npu_grouped_matmul，不走 dispatch_ffn_combine。',
        nodes: moeNodes,
        edges: moeEdges
      },
      resid: {
        label: 'Residual',
        title: 'Residual',
        summary: 'GemmaRMSNorm。L1 没有 residual，入口是 npu_gemma_rms_norm；从 L2 起是 npu_add_rms_norm_bias，权重传 1 + gamma。',
        nodes: [
          node('hprev', 'tensor', 'hidden_states', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '上一层 MLP 的输出。第 1 层这里是 Embedding。', 0, 0),
          node('rprev', 'tensor', 'residual', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '上一层交回的 residual。第 1 层进来时是空的。', 1, 0),
          node('ninw', 'weight', 'input_layernorm', '[hidden → hidden]', LN, 'AscendGemmaRMSNorm', '注意力前的 gamma。调用时传 1 + weight。', 2, 1),
          node('nin', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', 'L1 没有 residual，这一次是 npu_gemma_rms_norm。L2 起把上一层 MLP 加进 residual。', 1, 1),
          node('npostw', 'weight', 'post_attention_layernorm', '[hidden → hidden]', LN, 'AscendGemmaRMSNorm', '', 2, 2),
          node('npost', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '注意力输出加进 residual，再 RMSNorm。归一化后的 hidden 进 MoE。', 1, 2)
        ],
        edges: [
          ['hprev', 'nin'], ['rprev', 'nin'], ['ninw', 'nin'],
          ['nin', 'npost'], ['npostw', 'npost']
        ]
      },
      embed: {
        label: 'Embedding',
        title: 'Embedding',
        summary: '词表 248320。Index 取出 token id，词表切分时做掩码，GatherV2 查表。',
        nodes: [
          node('idx', 'op', 'Index', '[T]', RUN, 'torch.index_select', '前处理。从 batch 的 token 表里取出本步 id。', 0, 0),
          node('ids', 'tensor', 'input_ids', '[T]', VEMB, 'AscendVocabParallelEmbedding.forward', '', 0, 1),
          node('ge', 'op', 'GreaterEqual', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '词表切分时的范围掩码。单卡整表不做这一步。', 0, 2),
          node('lt', 'op', 'Less', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 3),
          node('land', 'op', 'LogicalAnd', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 4),
          node('sub', 'op', 'Sub', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 5),
          node('mul', 'op', 'Mul', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '', 0, 6),
          node('ew', 'weight', 'embed_tokens', '[vocab → hidden]', VEMB, 'AscendVocabParallelEmbedding', '', 1, 7),
          node('emb', 'op', 'GatherV2', '[T, hidden]', VEMB, 'UnquantizedEmbeddingMethod.embedding', 'F.embedding，设备核 GatherV2。', 0, 7),
          node('eh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendVocabParallelEmbedding.forward', '', 0, 8)
        ],
        edges: [
          ['idx', 'ids'], ['ids', 'ge'], ['ge', 'lt'], ['lt', 'land'], ['land', 'sub'], ['sub', 'mul'],
          ['mul', 'emb'], ['ew', 'emb'], ['emb', 'eh']
        ]
      },
      fnorm: {
        label: 'Final Norm',
        title: 'Final Norm',
        summary: '最后一层的 MLP 输出和 residual 在这个核里相加。',
        nodes: [
          node('nh', 'tensor', 'L40 hidden_states', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '最后一层 MLP 的输出。', 0, 0),
          node('nr', 'tensor', 'L40 residual', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '最后一层带出来的 residual。', 1, 0),
          node('ng', 'weight', 'norm', '[hidden → hidden]', LN, 'AscendGemmaRMSNorm', 'model.norm 的 gamma，调用时传 1 + weight。', 2, 0),
          node('nn', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', 'self.norm(hidden_states, residual)。', 1, 1),
          node('no', 'tensor', 'hidden_states', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 1, 2)
        ],
        edges: [
          ['nh', 'nn'], ['nr', 'nn'], ['ng', 'nn'], ['nn', 'no']
        ]
      },
      lmhead: {
        label: 'LM Head',
        title: 'LM Head',
        summary: '词表 248320。未量化时是 F.linear，greedy 再做一次 ArgMax。',
        nodes: [
          node('lh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendLogitsProcessor._apply_head', '', 0, 0),
          node('lw', 'weight', 'lm_head', '[hidden → vocab]', VEMB, 'ParallelLMHead', '', 1, 0),
          node('lg', 'op', 'F.linear', '[T, vocab]', VEMB, 'AscendLogitsProcessor._apply_head', '默认 UnquantizedEmbeddingMethod.apply。量化 lm_head 才改走 npu_quant_matmul。', 0, 1),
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

  graph.layout = function (sec, api) {
    var mods = this.modules;
    var attn = mods[sec.attn];
    var mlp = mods.moe;
    var resid = mods.resid;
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
    add('h-prev', 'tensor', rec(resid, 'hprev'), 'resid', cx(CX - 120, W), yy, W, H);
    add('r-prev', 'tensor', rec(resid, 'rprev'), 'resid', cx(CX + 120, W), yy, W, H);
    link('h-prev', 'n-in');
    link('r-prev', 'n-in');
    yy = row();
    add('n-in', 'op', rec(resid, 'nin'), 'resid', cx(CX, 250), yy, 250, H);
    add('n-in-w', 'weight', rec(resid, 'ninw'), 'resid', cx(CX + 250, W), yy, W, H);
    link('n-in-w', 'n-in');
    link('n-in', 'a-h');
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
      add('a-fuse', 'fusion', rec(attn, 'fuse'), 'full', cx(CX, 320), yy, 320, H);
      link('a-fuse', 'a-q', 'down', '', -120);
      link('a-fuse', 'a-k', 'down', '', -40);
      link('a-fuse', 'a-v', 'down', '', 40);
      link('a-fuse', 'a-gate', 'right');
      yy = row();
      add('a-q', 'tensor', rec(attn, 'q'), 'full', 36, yy, W, H);
      add('a-k', 'tensor', rec(attn, 'k'), 'full', 198, yy, W, H);
      add('a-v', 'tensor', rec(attn, 'v'), 'full', 360, yy, W, H);
      add('a-gate', 'tensor', rec(attn, 'gate'), 'full', 848, yy, W, H);
      link('a-k', 'a-cache');
      link('a-v', 'a-cache');
      link('a-q', 'a-fia', 'skirt', 'card');
      yy = row();
      add('a-cache', 'op', rec(attn, 'cacheop'), 'full', cx(CX + 40, 260), yy, 260, H);
      link('a-cache', 'a-kv');
      yy = row();
      add('a-kv', 'cache', rec(attn, 'kv'), 'full', 360, yy, W, H);
      link('a-kv', 'a-fia');
      yy = row();
      add('a-fia', 'op', rec(attn, 'fia'), 'full', 36, yy, 474, H);
      link('a-fia', 'a-ao');
      yy = row();
      add('a-ao', 'tensor', rec(attn, 'ao'), 'full', cx(CX - 80, W), yy, W, H);
      add('a-sig', 'op', rec(attn, 'sig'), 'full', 848, yy, W, H);
      link('a-gate', 'a-sig');
      link('a-ao', 'a-mul');
      link('a-sig', 'a-mul', 'left');
      yy = row();
      add('a-mul', 'op', rec(attn, 'mul'), 'full', cx(CX, 160), yy, 160, H);
      link('a-mul', 'a-gated');
      yy = row();
      add('a-gated', 'tensor', rec(attn, 'gated'), 'full', cx(CX - 120, W), yy, W, H);
      add('a-wo', 'weight', rec(attn, 'wo'), 'full', cx(CX + 120, W), yy, W, H);
      link('a-gated', 'a-o');
      link('a-wo', 'a-o');
      yy = row();
      add('a-o', 'op', rec(attn, 'o'), 'full', cx(CX, 180), yy, 180, H);
    }

    link('a-o', 'n-post');
    yy = row();
    add('n-post', 'op', rec(resid, 'npost'), 'resid', cx(CX, 250), yy, 250, H);
    add('n-post-w', 'weight', rec(resid, 'npostw'), 'resid', cx(CX + 250, W), yy, W, H);
    link('n-post-w', 'n-post');
    link('n-post', 'm-h', 'down', 'low');
    link('n-post', 's-h', 'right');
    yy = row(132);
    var yMoe = yy;
    add('m-h', 'tensor', rec(mlp, 'h'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-wg', 'weight', rec(mlp, 'wg'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-h', 'm-gate');
    link('m-wg', 'm-gate');
    yy = row();
    add('m-gate', 'op', rec(mlp, 'gate'), 'moe', cx(CX, 180), yy, 180, H);
    link('m-gate', 'm-logits');
    yy = row();
    add('m-logits', 'tensor', rec(mlp, 'logits'), 'moe', cx(CX, W), yy, W, H);
    link('m-logits', 'm-topk');
    yy = row();
    add('m-topk', 'op', rec(mlp, 'topk'), 'moe', cx(CX, 210), yy, 210, H);
    link('m-topk', 'm-ids');
    link('m-topk', 'm-wts');
    yy = row();
    add('m-ids', 'tensor', rec(mlp, 'ids'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-wts', 'tensor', rec(mlp, 'wts'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-ids', 'm-gmm1', 'skirt', 'card');
    yy = row();
    add('m-h2', 'tensor', rec(mlp, 'h'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-w1', 'weight', rec(mlp, 'w1'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-h2', 'm-gmm1');
    link('m-w1', 'm-gmm1');
    yy = row();
    add('m-gmm1', 'op', rec(mlp, 'gmm1'), 'moe', cx(CX, 220), yy, 220, H);
    link('m-gmm1', 'm-up');
    yy = row();
    add('m-up', 'tensor', rec(mlp, 'up'), 'moe', cx(CX, W), yy, W, H);
    link('m-up', 'm-swiglu');
    yy = row();
    add('m-swiglu', 'op', rec(mlp, 'swiglu'), 'moe', cx(CX, 180), yy, 180, H);
    link('m-swiglu', 'm-act');
    yy = row();
    add('m-act', 'tensor', rec(mlp, 'act'), 'moe', cx(CX - 120, W), yy, W, H);
    add('m-w2', 'weight', rec(mlp, 'w2'), 'moe', cx(CX + 120, W), yy, W, H);
    link('m-act', 'm-gmm2');
    link('m-w2', 'm-gmm2');
    yy = row();
    add('m-gmm2', 'op', rec(mlp, 'gmm2'), 'moe', cx(CX, 220), yy, 220, H);
    link('m-gmm2', 'm-routed');
    yy = row();
    add('m-routed', 'tensor', rec(mlp, 'routed'), 'moe', cx(CX, W), yy, W, H);

    var yS = yMoe;
    function srow() {
      var sy = yS;
      yS += 108;
      return sy;
    }
    var sy = srow();
    add('s-h', 'tensor', rec(mlp, 'sh'), 'moe', 600, sy, W, H);
    link('s-h', 's-gu');
    link('s-h', 's-gs', 'skirt', 'card');
    sy = srow();
    add('s-wgu', 'weight', rec(mlp, 'wgu'), 'moe', 800, sy, W, H);
    link('s-wgu', 's-gu');
    sy = srow();
    add('s-gu', 'op', rec(mlp, 'gu'), 'moe', 600, sy, 180, H);
    link('s-gu', 's-swiglu');
    sy = srow();
    add('s-swiglu', 'op', rec(mlp, 'sswiglu'), 'moe', 600, sy, 160, H);
    link('s-swiglu', 's-mid');
    sy = srow();
    add('s-mid', 'tensor', rec(mlp, 'smid'), 'moe', 600, sy, W, H);
    add('s-wd', 'weight', rec(mlp, 'wd'), 'moe', 800, sy, W, H);
    link('s-mid', 's-down');
    link('s-wd', 's-down');
    sy = srow();
    add('s-down', 'op', rec(mlp, 'down'), 'moe', 600, sy, 180, H);
    link('s-down', 's-mul');
    sy = srow();
    add('s-swg', 'weight', rec(mlp, 'swg'), 'moe', 800, sy, W, H);
    link('s-swg', 's-gs');
    sy = srow();
    add('s-gs', 'op', rec(mlp, 'gs'), 'moe', 800, sy, 140, H);
    link('s-gs', 's-sig');
    sy = srow();
    add('s-sig', 'op', rec(mlp, 'ssig'), 'moe', 800, sy, 140, H);
    link('s-sig', 's-mul', 'left');
    sy = srow();
    add('s-mul', 'op', rec(mlp, 'smul'), 'moe', 600, sy, 160, H);
    link('s-mul', 's-shared');
    sy = srow();
    add('s-shared', 'tensor', rec(mlp, 'shared'), 'moe', 600, sy, W, H);

    y = Math.max(y, yS);
    yy = row();
    add('m-add', 'op', rec(mlp, 'add'), 'moe', cx(CX + 80, 200), yy, 200, H);
    link('m-routed', 'm-add', 'skirt', 'card');
    link('s-shared', 'm-add', 'left');
    link('m-add', 'm-out');
    yy = row();
    add('m-out', 'tensor', rec(mlp, 'out'), 'moe', cx(CX, W), yy, W, H);
    add('m-res', 'tensor', rec(mlp, 'res'), 'moe', 36, yy, W, H);
    y += H + 28;

    var attnIds = [];
    var moeIds = [];
    var sharedIds = [];
    api.scene.nodes.forEach(function (n) {
      if (n.id.indexOf('s-') === 0) sharedIds.push(n.id);
      else if (n.id.indexOf('a-') === 0) attnIds.push(n.id);
      else if (n.id.indexOf('m-') === 0 && n.id !== 'm-out' && n.id !== 'm-res' && n.id !== 'm-add') moeIds.push(n.id);
    });
    api.frame(attnIds, sec.attn === 'gdn' ? 'Gated DeltaNet' : 'Gated Attention');
    api.frame(moeIds, 'Routed MoE');
    api.frame(sharedIds, 'Shared Expert');
    api.residual('n-post', 'm-res', 'top');
    api.scene.width = 1040;
    api.scene.height = y;
    return api.scene;
  };

  // 书挡。L1 没有 residual，入口是 RmsNorm；MX 部署时它先归一化再量化，落 RmsNormDynamicMxQuant。
  // 单卡整表，Embedding 不做词表范围掩码，ge / lt / land / sub / mul 没有真实核可挂。
  setProfile(graph.modules.resid.nodes, 'nin', PROF_ADDRMS);
  setProfile(graph.modules.resid.nodes, 'npost', PROF_ADDRMS);
  setProfile(graph.modules.fnorm.nodes, 'nn', ['GemmaRmsNorm', 'aclnnAddRmsNorm_AddRmsNorm_AddRmsNorm']);
  setProfile(graph.modules.embed.nodes, 'idx', ['aclnnIndex_IndexAiCore_Index']);
  setProfile(graph.modules.embed.nodes, 'emb', ['aclnnEmbedding_EmbeddingAiCore_Embedding', 'aclnnEmbedding_GatherV2AiCore_GatherV2']);
  setProfile(graph.modules.lmhead.nodes, 'lg', PROF_MM);
  setProfile(graph.modules.lmhead.nodes, 'am', ['aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2']);

  var models = root.PAE_VLLM_MODELS || (root.PAE_VLLM_MODELS = []);
  models.push({
    id: 'qwen3_x_35b',
    label: 'Qwen3.5/3.6-35B-A3B',
    versions: [{ id: '0.30.0rc2', graph: 'main' }],
    graphs: { main: graph }
  });
})(typeof window !== 'undefined' ? window : globalThis);
