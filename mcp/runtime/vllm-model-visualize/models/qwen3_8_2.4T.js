/* Qwen3.8-2.4T-A95B。对照 vllm-ascend v0.30.0rc2。
 * 架构 Qwen3_5MoeForCausalLM，model_type = qwen3_5_moe_text。纯文本，没有视觉塔。
 * 92 层，每四层是 3 个 Gated DeltaNet + 1 个 Gated Attention，后半都是 MoE。
 * 装上的补丁和 Qwen3.5 相同：AscendQwen3NextAttention、AscendGatedDeltaNetAttention。
 * rope_parameters 没有 mrope_section，全注意力不走 triton_split_qkv_rmsnorm_mrope，
 * 而是 npu_gemma_rms_norm 再加 npu_rotary_embedding。
 * output_gate_type = swish，GDN 里被改成 silu，和默认门相同。
 * 官方 config 没有 quantization_config，Linear 走 unquantized_gemm → F.linear。
 * 浏览器不解析 Python。
 */
(function (root) {
  var GDN = 'vllm_ascend/ops/gdn.py';
  var PATCH = 'vllm_ascend/patch/worker/patch_qwen3_5.py';
  var LN = 'vllm_ascend/ops/layernorm.py';
  var LIN = 'vllm_ascend/ops/linear.py';
  var ATT = 'vllm_ascend/attention/attention_v1.py';
  var DEV = 'vllm_ascend/device/device_op.py';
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
    node('h', 'tensor', 'hidden_states', '[T, hidden]', GDN, 'AscendGatedDeltaNetAttention.forward', 'hidden = 8192。gqa_interleaved_layout = false，不走 fused_qkvzba_split_reshape_cat。', 0, 0),
    node('wqkv', 'weight', 'in_proj_qkvz', '[hidden → qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'K 头 16×128，V 头 128×128。qkv 宽 20480，z 宽 16384，合起来 36864。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, qkv + z]', LIN, 'AscendUnquantizedLinearMethod.apply', 'torch.ops.vllm.unquantized_gemm。W8A8 检查点才会换成 npu_quant_matmul，官方 BF16 配置不是这条。', 0, 1),
    node('mqkv', 'tensor', 'mixed_qkv', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention.forward', 'split 出的前半，宽 key_dim×2 + value_dim = 20480。', 0, 2),
    node('z', 'tensor', 'z', '[T, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', 'split 出的输出门，留给后面的 RMSNormGated。V 头 128，head 128。', 1, 2),
    node('wba', 'weight', 'in_proj_ba', '[hidden → 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', 'b 和 a 各 128 维，合起来 256。', 1, 3),
    node('ba', 'op', 'F.linear', '[T, 2 × v_heads]', LIN, 'AscendUnquantizedLinearMethod.apply', '再 view 成 b、a。不是单独的 kernel。', 0, 3),
    node('a', 'tensor', 'a', '[T, 128]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成衰减 g。', 0, 4),
    node('b', 'tensor', 'b', '[T, 128]', GDN, 'AscendGatedDeltaNetAttention._split_ba_for_tp', '送进 qwen_gdn_attention_core，内部变成 beta。', 1, 4),
    node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '打包后的权重是 [4, conv_dim]。conv_dim = 20480，kernel 宽 linear_conv_kernel_dim = 4。', 2, 4),
    node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '按 V 头 128 逐元素用。A_log 是 fp32。', 3, 4),
    node('core', 'fusion', 'qwen_gdn_attention_core', 'core_attn_out, kv cache', GDN, 'AscendGatedDeltaNetAttention.forward', 'torch.ops.vllm.qwen_gdn_attention_core。一次调用收进 conv、gating、l2norm 和 recurrent，并按 slot 读写两份 kv cache。点开查看内部。', 0, 5),
    node('cout', 'tensor', 'core_attn_out', '[T, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '', 0, 6),
    node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 conv 状态，self.kv_cache[0]。causal_conv1d_update 按 cache index 读写，下一次 decode 从这里读。', 1, 6),
    node('ssm', 'cache', 'kv cache', '[128, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.forward', '这次调用写入的 ssm 状态，self.kv_cache[1]。recurrent 按 state index 读写。dtype 来自 mamba_ssm_dtype = float32。', 2, 6),
    node('wn', 'weight', 'norm', '[head_dim → head_dim]', LN, 'AscendRMSNormGated.forward_oot', 'RMSNormGated 的 gamma，head_v_dim = 128。config 写 swish，qwen_gdn_linear_attn 把它改成 silu。', 1, 12),
    node('rms', 'op', 'layer_norm_fwd_npu', '[T, 128, 128]', LN, 'AscendRMSNormGated.forward_oot', 'Triton 核 _layer_norm_fwd_1pass_kernel_npu。norm_before_gate，z 走 silu。', 0, 13),
    node('gated', 'tensor', 'core_attn_out', '[T, value_dim]', GDN, 'AscendGatedDeltaNetAttention.forward', '把头拼回去，value_dim = 16384。', 0, 14),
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
      node('a', 'tensor', 'a', '[T, 128]', GDN, 'qwen_gdn_attention_core', '', 2, 0),
      node('b', 'tensor', 'b', '[T, 128]', GDN, 'qwen_gdn_attention_core', '', 3, 0),
      node('wc', 'weight', 'conv1d', '[conv_dim → conv_dim]', GDN, 'initialize_packed_conv_weight', '', 0, 1),
      node('conv', 'op', 'causal_conv1d_update', '[T, qkv]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 fla_npu.ops.ascendc.causal_conv1d_update，按 cache index 读写下面的 kv cache。prefill 换成 causal_conv1d_fn。', 1, 1),
      node('wa', 'weight', 'A_log / dt_bias', '[v_heads → v_heads]', GDN, 'DeviceOperator.fused_gdn_gating', '', 2, 1),
      node('gating', 'op', 'fused_gdn_gating', '[1, T, 128]', DEV, 'DeviceOperator.fused_gdn_gating', INSIDE + '一次 Triton 启动，核是 fused_gdn_gating_kernel。g = -exp(A_log) * softplus(a + dt_bias)，beta = sigmoid(b)。', 3, 1),
      node('q', 'tensor', 'q', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'rearrange 拆出来的，不是单独 kernel。', 0, 2),
      node('k', 'tensor', 'k', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', '', 1, 2),
      node('cstate', 'cache', 'kv cache', 'conv_dim × 3', GDN, 'causal_conv1d_update', '写入 self.kv_cache[0]。k 不做这份 cache，conv 状态是 mixed_qkv 的滑窗。', 2, 2),
      node('g', 'tensor', 'g', '[1, T, 128]', DEV, 'DeviceOperator.fused_gdn_gating', 'fp32，小于等于 0。', 3, 2),
      node('l2q', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 q 调用一次。', 0, 3),
      node('l2k', 'op', 'l2norm_fwd', '[T, 16, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 对 k 再调用一次。', 1, 3),
      node('v', 'tensor', 'v', '[T, 128, 128]', GDN, 'AscendGatedDeltaNetAttention.rearrange_mixed_qkv', 'V 不做 l2norm，直接进 recurrent。', 2, 3),
      node('beta', 'tensor', 'beta', '[1, T, 128]', DEV, 'DeviceOperator.fused_gdn_gating', '', 3, 3),
      node('qn', 'tensor', 'q', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 0, 4),
      node('kn', 'tensor', 'k', '[T, 16, 128]', GDN, 'l2norm_fwd', '', 1, 4),
      node('rec', 'op', 'recurrent_gated_delta_rule', '[T, 128, 128]', GDN, 'AscendGatedDeltaNetAttention._forward_core', INSIDE + 'decode 走 fla_npu.ops.ascendc.recurrent_gated_delta_rule，按 state index 读写下面的 kv cache。prefill 在 npu_chunk_gated_delta_rule 探针通过时走它，否则走 chunk_gated_delta_rule。', 1, 5),
      node('cout', 'tensor', 'core_attn_out', '[T, 128, 128]', GDN, 'qwen_gdn_attention_core', '', 0, 6),
      node('ssm', 'cache', 'kv cache', '[128, 128, 128]', GDN, 'recurrent_gated_delta_rule', '写入 self.kv_cache[1]。下一次 decode 从这里读。', 2, 6)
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
    node('h', 'tensor', 'hidden_states', '[T, hidden]', PATCH, 'AscendQwen3NextAttention.forward', 'hidden = 8192。没有 mrope_section，不进 triton_split_qkv_rmsnorm_mrope。', 0, 0),
    node('wqkv', 'weight', 'qkv_proj', '[hidden → 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', 'attn_output_gate 打开。Q 64×256 再乘 2，KV 4×256。合起来 34816。', 1, 0),
    node('qkv', 'op', 'F.linear', '[T, 2×q + 2×kv]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 1),
    node('q', 'tensor', 'q', '[T, 64, 256]', PATCH, 'AscendQwen3NextAttention.forward', '从 qkv 拆出来，不是单独 kernel。', 0, 2),
    node('k', 'tensor', 'k', '[T, 4, 256]', PATCH, 'AscendQwen3NextAttention.forward', '', 1, 2),
    node('v', 'tensor', 'v', '[T, 4, 256]', PATCH, 'AscendQwen3NextAttention.forward', '不进 RMSNorm，也不进 RoPE。', 2, 2),
    node('gate', 'tensor', 'gate', '[T, 64 × 256]', PATCH, 'AscendQwen3NextAttention.forward', 'q 的另一半，sigmoid 在注意力之后。', 3, 2),
    node('wq', 'weight', 'q_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', 'head_dim = 256。调用时传 1 + weight。', 0, 3),
    node('wk', 'weight', 'k_norm', '[head_dim → head_dim]', LN, 'AscendGemmaRMSNorm', '', 2, 3),
    node('qn', 'op', 'npu_gemma_rms_norm', '[T, 64, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', 'residual 为空，走 DeviceOperator.npu_gemma_rms_norm。', 1, 3),
    node('kn', 'op', 'npu_gemma_rms_norm', '[T, 4, 256]', LN, 'AscendGemmaRMSNorm.forward_oot', '', 3, 3),
    node('rope', 'op', 'npu_rotary_embedding', '[T, heads, 256]', ROPE, 'AscendRotaryEmbedding.forward_oot', 'torch.ops.vllm.npu_rotary_embedding。partial_rotary_factor = 0.25，只旋转 64 维。', 1, 4),
    node('qr', 'tensor', 'q', '[T, 64, 256]', ROPE, 'AscendRotaryEmbedding.forward_oot', '', 0, 5),
    node('kr', 'tensor', 'k', '[T, 4, 256]', ROPE, 'AscendRotaryEmbedding.forward_oot', '', 1, 5),
    node('cacheop', 'op', 'npu_scatter_pa_kv_cache', 'kv cache', DEV, 'DeviceOperator.reshape_and_cache', 'torch_npu.npu_scatter_pa_kv_cache，cache_mode = Norm。写 K 和 V。', 0, 6),
    node('kv', 'cache', 'kv cache', 'k, v', ATT, 'AscendAttentionBackendImpl.reshape_and_cache', 'npu_scatter_pa_kv_cache 按 slot 写入的分页 KV。npu_fused_infer_attention_score 按 block table 读回来。', 1, 6),
    node('fia', 'op', 'npu_fused_infer_attention_score', '[T, 64, 256]', DEV, 'DeviceOperator.npu_fused_infer_attention_score', '默认 AscendAttentionBackend。input_layout = TND。', 0, 7),
    node('ao', 'tensor', 'attn_out', '[T, 64 × 256]', ATT, 'AscendAttentionBackendImpl.forward', '', 0, 8),
    node('sig', 'op', 'Sigmoid', '[T, 64 × 256]', PATCH, 'AscendQwen3NextAttention.forward', 'torch.sigmoid(gate)。', 1, 8),
    node('mul', 'op', 'Mul', '[T, 64 × 256]', PATCH, 'AscendQwen3NextAttention.forward', 'attn_output * gate。', 0, 9),
    node('gated', 'tensor', 'attn_out', '[T, 64 × 256]', PATCH, 'AscendQwen3NextAttention.forward', '', 0, 10),
    node('wo', 'weight', 'o_proj', '[q_dim → hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', 'q_dim = 64 × 256。', 1, 10),
    node('o', 'op', 'F.linear', '[T, hidden]', LIN, 'AscendUnquantizedLinearMethod.apply', '', 0, 11),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', PATCH, 'AscendQwen3NextAttention.forward', '', 0, 12)
  ];
  var fullEdges = [
    ['h', 'qkv'], ['wqkv', 'qkv'],
    ['qkv', 'q'], ['qkv', 'k'], ['qkv', 'v'], ['qkv', 'gate'],
    ['q', 'qn'], ['wq', 'qn'], ['k', 'kn'], ['wk', 'kn'],
    ['qn', 'rope'], ['kn', 'rope'], ['rope', 'qr'], ['rope', 'kr'],
    ['kr', 'cacheop'], ['v', 'cacheop'], ['cacheop', 'kv'],
    ['qr', 'fia'], ['kv', 'fia'], ['fia', 'ao'],
    ['gate', 'sig'], ['sig', 'mul'], ['ao', 'mul'],
    ['mul', 'gated'], ['gated', 'o'], ['wo', 'o'], ['o', 'out']
  ];

  var moeNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', FMOE, 'AscendMoERunner._apply_router_linear', '512 个专家，每 token 10 个。hidden = 8192，moe_intermediate_size = 2048。', 0, 0),
    node('wg', 'weight', 'gate.weight', '[hidden → experts]', LIN, 'AscendUnquantizedLinearMethod.apply', 'ReplicatedLinear，512 列。', 1, 0),
    node('gate', 'op', 'F.linear', '[T, 512]', FMOE, 'AscendMoERunner._apply_router_linear', 'gate(hidden)。没有 weight_fp32 时走注册的 Linear。', 0, 1),
    node('logits', 'tensor', 'router_logits', '[T, 512]', FMOE, 'AscendMoERunner._apply_router_linear', '', 0, 2),
    node('topk', 'op', 'moe_gating_top_k', 'topk_ids, topk_weights', DEV, 'DeviceOperator.moe_gating_top_k', 'softmax，norm_type = 0，renorm = 1，k = 10。A5 的同名入口是 torch_npu.npu_moe_gating_top_k。', 0, 3),
    node('ids', 'tensor', 'topk_ids', '[T, 10]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 0, 4),
    node('wts', 'tensor', 'topk_weights', '[T, 10]', ROUTER, 'AscendFusedTopKRouter._compute_routing', '', 1, 4),
    node('w1', 'weight', 'expert w13', '[hidden → 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'w13_weight。inter = 2048。', 1, 5),
    node('gmm1', 'op', 'npu_grouped_matmul', '[n, 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', 'dispatch 之后的第一段 GEMM。通信算子不画。', 0, 5),
    node('up', 'tensor', 'gate_up', '[n, 2 × inter]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm1', '', 0, 6),
    node('swiglu', 'op', 'npu_swiglu', '[n, inter]', MMLP, '_unified_apply_activation', 'hidden_act = silu。', 0, 7),
    node('act', 'tensor', 'expert_act', '[n, inter]', MMLP, '_unified_apply_activation', '', 0, 8),
    node('w2', 'weight', 'expert w2', '[inter → hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 1, 9),
    node('gmm2', 'op', 'npu_grouped_matmul', '[n, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '', 0, 9),
    node('routed', 'tensor', 'routed', '[T, hidden]', EXP, 'AscendUnquantizedFusedMoEMethod.apply_gmm2', '按 topk 收回 token 之后的 routed 输出。', 0, 10),
    node('sh', 'tensor', 'hidden_states', '[T, hidden]', SHARED, 'AscendSharedExperts.part1', '同一个 post-attn hidden，送进 shared expert。', 2, 0),
    node('wgu', 'weight', 'shared gate_up', '[hidden → 2 × inter]', LIN, 'AscendUnquantizedLinearMethod.apply', 'shared_expert_intermediate_size = 2048。', 3, 1),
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

  // profile 是 kernel_details.csv 的 Name。2.4T 没有自己的 profiling，落点迁移自
  // 同版本 vllm-ascend 的 Qwen3.5-35B-A3B（tp=4，22 步，rank0 20260903130152032）。
  // 同一条代码路径，核名不带形状。大 T 的 GEMM 换 MatMulV3，和 MatMulV2 都保留，V2 在前。
  // 一个节点对应多个设备核时写成数组（prefill / decode，或 L1 / L2 起）。
  var PROF_MM = [
    'aclnnMatmul_MatMulCommon_MatMulV2',
    'aclnnMatmul_MatMulV3Common_MatMulV3'
  ];
  var PROF_GMM = ['aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul'];
  var PROF_DELTA = [
    'aclnnChunkGatedDeltaRule_ChunkGatedDeltaRule_ChunkGatedDeltaRule',
    'aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule'
  ];
  var PROF_SIG = ['aclnnSigmoid_SigmoidAiCore_Sigmoid'];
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

  // 没有 mrope 融合核。qn/kn 是 npu_gemma_rms_norm，35B 样本里 L1 的同名算子落到 GemmaRmsNorm。
  // rope 是 npu_rotary_embedding。35B 把 RoPE 收进 split_qkv_rmsnorm_mrope_kernel，样本里没有单独的 RoPE 核。
  // v0.30.0rc2 在有 Triton 时（这份样本有 Triton 核）落到 _triton_rope。
  setProfile(fullNodes, 'qkv', PROF_MM);
  setProfile(fullNodes, 'qn', ['GemmaRmsNorm']);
  setProfile(fullNodes, 'kn', ['GemmaRmsNorm']);
  setProfile(fullNodes, 'rope', ['_triton_rope']);
  setProfile(fullNodes, 'cacheop', ['aclnnScatterPaKvCache_ScatterPaKvCache_ScatterPaKvCache']);
  setProfile(fullNodes, 'fia', ['FusedInferAttentionScore']);
  setProfile(fullNodes, 'sig', PROF_SIG);
  setProfile(fullNodes, 'mul', ['aclnnMul_MulAiCore_Mul']);
  setProfile(fullNodes, 'o', PROF_MM);

  setProfile(moeNodes, 'gate', PROF_MM);
  setProfile(moeNodes, 'topk', ['MoeGatingTopK']);
  setProfile(moeNodes, 'gmm1', PROF_GMM);
  setProfile(moeNodes, 'gmm2', PROF_GMM);
  setProfile(moeNodes, 'swiglu', ['SwiGlu']);
  setProfile(moeNodes, 'gu', PROF_MM);
  setProfile(moeNodes, 'down', PROF_MM);
  setProfile(moeNodes, 'gs', PROF_MM);
  setProfile(moeNodes, 'sswiglu', ['SwiGlu']);
  setProfile(moeNodes, 'ssig', PROF_SIG);
  setProfile(moeNodes, 'smul', ['aclnnMul_MulAiCore_Mul']);
  setProfile(moeNodes, 'add', ['aclnnAdd_AddAiCore_Add', 'aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList']);

  var layers = [];
  for (var i = 0; i < 92; i++) {
    var full = i % 4 === 3;
    layers.push({
      attn: full ? 'full' : 'gdn',
      mlp: 'moe',
      title: full ? 'Full Attention + MoE' : 'GDN + MoE'
    });
  }

  var graph = {
    source: '算子来自 vllm-ascend v0.30.0rc2 的 Qwen3.8-2.4T-A95B 文本解码层。',
    shapeTerms: [
      { key: 'T', text: '这一步的 token 数。Prefill 是本步序列长度，decode 通常每个请求是 1。' },
      { key: 'hidden', text: 'hidden_size，Qwen3.8-2.4T-A95B 是 8192。' },
      { key: 'qkv', text: 'GDN 的 mixed_qkv 宽度。key_dim × 2 + value_dim = 20480。' },
      { key: 'z', text: 'GDN 的输出门 z 的宽度，等于 value_dim = 16384。' },
      { key: 'conv_dim', text: 'GDN 的 conv 状态宽度，等于 qkv 宽 20480。' },
      { key: 'v_heads', text: 'GDN 的 V 头数，value 128 个头。' },
      { key: 'head_dim', text: '注意力单头宽度。GDN 是 128，Full 的 Q/K 是 256。' },
      { key: 'value_dim', text: 'GDN 拼回头后的 V 宽度，128 × 128 = 16384。' },
      { key: 'q_dim', text: 'Full 层的 Q 宽度，64 × 256 = 16384。' },
      { key: 'q', text: 'Full 层从 qkv 拆出的 Q 那一半。' },
      { key: 'kv', text: 'Full 层从 qkv 拆出的 K/V，各 4 个头。' },
      { key: 'heads', text: 'Full 层 RoPE 写的头那一维。Q 64 个头，K 4 个头，单头宽 256。' },
      { key: 'experts', text: '路由专家总数，n_routed_experts = 512。' },
      { key: 'inter', text: '专家 FFN 的中间宽度，moe_intermediate_size = 2048。shared expert 同样是 2048。' },
      { key: 'n', text: '按专家派发之后的行数。一个 token 会复制到它选中的每个专家上，所以通常大于 T。' },
      { key: 'vocab', text: '词表大小，vocab_size = 248320。' },
      { key: '16', text: 'GDN 的 query / key 头数。' },
      { key: '64', text: 'Full 层的 query 头数。' },
      { key: '4', text: 'Full 层的 K/V 头数。' },
      { key: '128', text: 'GDN 的 V 头数，也是 GDN 的 head_dim，以及 ssm 状态的第一维。' },
      { key: '256', text: 'Full 层的 head_dim。' },
      { key: '10', text: '每个 token 选中的专家数，num_experts_per_tok = 10。' },
      { key: '512', text: '路由专家总数。' }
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
        label: 'GDN · 69 层',
        title: 'Gated DeltaNet + MoE',
        from: 0,
        to: 2,
        note: 'L1–L3、L5–L7、…、L89–L91。每四层的前三层，层与层同构。',
        attn: 'gdn',
        mlp: 'moe'
      },
      {
        label: 'Full · 23 层',
        title: 'Gated Attention + MoE',
        from: 3,
        to: 3,
        note: 'L4、L8、…、L92。full_attention_interval = 4。',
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
        summary: '文本 RoPE。Q/K 各一次 npu_gemma_rms_norm，再一次 npu_rotary_embedding。没有 MRoPE 融合核。',
        nodes: fullNodes,
        edges: fullEdges
      },
      moe: {
        label: 'MoE',
        title: 'Softmax TopK + Shared Expert',
        summary: '512 选 10，再加一个中间维 2048 的 shared expert。BF16 走 npu_grouped_matmul，不走 dispatch_ffn_combine。',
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
          node('nh', 'tensor', 'L92 hidden_states', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '最后一层 MLP 的输出。', 0, 0),
          node('nr', 'tensor', 'L92 residual', '[T, hidden]', LN, 'AscendGemmaRMSNorm.forward_oot', '最后一层带出来的 residual。', 1, 0),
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
      link('a-mqkv', 'a-core', 'skirt', 'card');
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
      link('a-qkv', 'a-q', 'down', '', -90);
      link('a-qkv', 'a-k', 'down', '', 40);
      link('a-qkv', 'a-v', 'down', '', 140);
      link('a-qkv', 'a-gate', 'right');
      yy = row();
      add('a-q', 'tensor', rec(attn, 'q'), 'full', 24, yy, 130, H);
      add('a-wq', 'weight', rec(attn, 'wq'), 'full', 164, yy, 130, H);
      add('a-k', 'tensor', rec(attn, 'k'), 'full', 304, yy, 130, H);
      add('a-wk', 'weight', rec(attn, 'wk'), 'full', 444, yy, 130, H);
      add('a-v', 'tensor', rec(attn, 'v'), 'full', 584, yy, 130, H);
      add('a-gate', 'tensor', rec(attn, 'gate'), 'full', 848, yy, W, H);
      link('a-q', 'a-qn');
      link('a-wq', 'a-qn');
      link('a-k', 'a-kn');
      link('a-wk', 'a-kn');
      yy = row();
      add('a-qn', 'op', rec(attn, 'qn'), 'full', 24, yy, 270, H);
      add('a-kn', 'op', rec(attn, 'kn'), 'full', 304, yy, 270, H);
      link('a-qn', 'a-rope');
      link('a-kn', 'a-rope');
      yy = row();
      add('a-rope', 'op', rec(attn, 'rope'), 'full', 24, yy, 550, H);
      link('a-rope', 'a-qr');
      link('a-rope', 'a-kr');
      yy = row();
      add('a-qr', 'tensor', rec(attn, 'qr'), 'full', 36, yy, W, H);
      add('a-kr', 'tensor', rec(attn, 'kr'), 'full', 198, yy, W, H);
      link('a-kr', 'a-cache');
      link('a-v', 'a-cache', 'skirt', 'card');
      link('a-qr', 'a-fia', 'skirt', 'out');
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

  setProfile(graph.modules.resid.nodes, 'nin', ['GemmaRmsNorm', 'AddRmsNormBias']);
  setProfile(graph.modules.resid.nodes, 'npost', ['AddRmsNormBias']);
  setProfile(graph.modules.embed.nodes, 'idx', ['aclnnIndex_IndexAiCore_Index']);
  setProfile(graph.modules.embed.nodes, 'ge', ['aclnnGeScalar_GreaterEqual_GreaterEqual']);
  setProfile(graph.modules.embed.nodes, 'lt', ['aclnnLtScalar_LessAiCore_Less']);
  setProfile(graph.modules.embed.nodes, 'land', ['aclnnBitwiseAndTensor_LogicalAndAiCore_LogicalAnd']);
  setProfile(graph.modules.embed.nodes, 'sub', ['aclnnSub_SubAiCore_Sub', 'aclnnSubs_SubAiCore_Sub']);
  setProfile(graph.modules.embed.nodes, 'mul', ['aclnnMul_MulAiCore_Mul', 'aclnnMuls_MulAiCore_Mul']);
  setProfile(graph.modules.embed.nodes, 'emb', ['aclnnEmbedding_GatherV2AiCore_GatherV2']);
  setProfile(graph.modules.fnorm.nodes, 'nn', ['AddRmsNormBias']);
  setProfile(graph.modules.lmhead.nodes, 'lg', PROF_MM);
  setProfile(graph.modules.lmhead.nodes, 'am', ['aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2']);

  var models = root.PAE_VLLM_MODELS || (root.PAE_VLLM_MODELS = []);
  models.push({
    id: 'qwen3_8',
    label: 'Qwen3.8-2.4T-A95B',
    versions: [{ id: '0.30.0rc2', graph: 'main' }],
    graphs: { main: graph }
  });
})(typeof window !== 'undefined' ? window : globalThis);
