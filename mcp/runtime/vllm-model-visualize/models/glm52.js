/* GLM5.2 / GLM5.3 是同一个模型，算子路径只写一份。
 * 对照源码：/root/vllm-ascend，按当前树的 vLLM 0.30 发布线
 * （vllm_version_is("0.30.0")，patch_deepseek_v2.py 里 “0.30+”）。
 * 入口：models/__init__.py 注册 GlmMoeDsaForCausalLM
 *   → models/deepseek_mtp.py AscendGlmMoeDsaForCausalLM。
 * 层配方：78 层注意力都走 SFA。前 3 层后半是 FFN，且都会跑 LI。
 * 后 75 层后半是 MoE，indexer_types 为 shared/full 交替：
 * 每四层只有一层（L7、L11、…、L75）会跑 LI，其余复用 top-k。
 * 不从 glm5next 取算子。浏览器不解析 Python。
 * A5 的核名和 shape 以 GLM5.2/5.3算子结构 为准。同一功能的多个 profiling Name 写成数组。
 */
(function (root) {
  var SFA = 'vllm_ascend/attention/sfa_v1.py';
  var SFACP = 'vllm_ascend/attention/context_parallel/sfa_cp.py';
  var IDX = 'vllm_ascend/attention/indexer.py';
  var PATCH = 'vllm_ascend/patch/worker/patch_deepseek_v2.py';
  var DEV = 'vllm_ascend/device/device_op.py';
  var W8 = 'vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py';
  var W8S = 'vllm_ascend/quantization/methods/w8a8/w8a8_static.py';
  var LIN = 'vllm_ascend/ops/linear.py';
  var MOE = 'vllm_ascend/ops/fused_moe/fused_moe.py';
  var ACT = 'vllm_ascend/ops/activation.py';
  var LN = 'vllm_ascend/ops/layernorm.py';
  var DISP = 'vllm_ascend/ops/fused_moe/token_dispatcher.py';
  var ROUTER = 'vllm_ascend/ops/fused_moe/router/fused_topk_router.py';
  var COMM = 'vllm_ascend/ops/fused_moe/moe_comm_method.py';
  var EXP = 'vllm_ascend/ops/fused_moe/routed_experts.py';
  var MMLP = 'vllm_ascend/ops/fused_moe/moe_mlp.py';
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

  var sfaNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', SFA, 'AscendSparseFlashAttention.forward', '', 0, 0),
    node('w_mla', 'weight', 'MLA weights', '[hidden → q_lora, kv_lora]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '入口两段：weight_dq 是 [hidden → q_lora_rank]，weight_dkv_kr 是 [hidden → kv_lora_rank + qk_rope_head_dim]。weight_uq_qr、weight_uk 在融合内部，各自也是 [入 → 出]。外加 q/kv RMSNorm gamma。', 1, 0),
    node('prolog', 'fusion', 'npu_mla_prolog_v3', 'ql_nope, q_pe, kv cache', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', 'Q/KV 投影、RMSNorm、RoPE、W_UK 和 cache 写入收成这一次调用。GLM5.3 样本的外层核是 MlaPrologV3，一次写出 ql_nope、q_pe 和 packed KV。点开是同一次调用拆开后的内部。q 和 kv 的拆分是 Slice，不单列。', 0, 1),
    node('ql', 'tensor', 'ql_nope', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '', 0, 2),
    node('qpe', 'tensor', 'q_pe', '[T, local_heads, qk_rope_head_dim]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '', 1, 2),
    node('kv', 'cache', 'kv cache', '[blocks, block, 1, 656]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', 'A5 主 KV 是打包页：k_nope 512 + k_pe 128 + scale 16。ScatterPaCache 写入，KvQuantSparseFlashAttention 再按 topk 读。', 2, 2),
    node('qtr', 'op', 'transpose', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._q_proj_and_k_up_proj', 'ql_nope 的转置。A5 的 TransposeBatchMatMul 自己带 perm，这份样本没有单独的 Transpose 核。', 0, 3),
    node('topk', 'tensor', 'topk_indices', '[T, 1, 2048]', PATCH, '_should_skip_indexer_init', '本层 indexer_types 为 shared，不建 Indexer，复用前面跑过 LI 的层写入的 top-k。A5 的 KvQuantSparseFlashAttention 读到的是 [T, 1, 2048]。', 3, 2),
    node('sfa', 'op', 'npu_kv_quant_sparse_flash_attention', '[T, local_heads, kv_lora_rank]', DEV, 'DeviceOperator.execute_sparse_flash_attention_process', 'A5 走 torch_npu.npu_kv_quant_sparse_flash_attention。query 是 [T, local_heads, 576]（512 + 64），输出是 [T, local_heads, kv_lora_rank]。KV 是打包后的 [blocks, block, 1, 656]。', 0, 4),
    node('ao', 'tensor', 'attn_out', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._execute_sparse_flash_attention_process', '', 0, 5),
    node('wo', 'weight', 'W_UV', '[kv_lora_rank → v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', '', 1, 5),
    node('vup', 'op', 'npu_transpose_batchmatmul', '[T, local_heads, v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', 'A5 核是 TransposeBatchMatMul。[T, local_heads, 512] × [local_heads, 512, 256] → [T, local_heads, v_head_dim]。随后 reshape 成 [T, local_heads × v_head_dim] 才进 o_proj。', 0, 6),
    node('vu', 'tensor', 'v', '[T, local_heads × v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', 'reshape 之后的 V。A5 的 o_proj 输入是 [T, 16384]。', 0, 7),
    node('ow', 'weight', 'o_proj', '[local_heads × v_head_dim → hidden]', W8S, 'AscendW8A8LinearMethod.apply', '输出投影的 Linear 权重。', 1, 9),
    node('oq', 'op', 'npu_dynamic_mx_quant', '[T, local_heads × v_head_dim]', W8, 'torch_npu.npu_dynamic_mx_quant', 'o_proj 的激活量化。A5 是 DynamicMxQuant，量化后的矩阵乘是 QuantBatchMatmulV3。o_proj 这份样本走 QuantMatmulV5，输入 [T, 16384]，输出 [T, hidden]。', 0, 8),
    node('o', 'op', 'npu_quant_matmul', '[T, hidden]', W8S, 'AscendW8A8LinearMethod.apply', '_finalize_o_proj 里是 self.o_proj(attn_output)。先 npu_quantize，再这一次 npu_quant_matmul。', 0, 9),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', SFA, 'AscendSparseFlashAttention.forward', '', 0, 10)
  ];
  var sfaEdges = [
    ['h', 'prolog'], ['w_mla', 'prolog'],
    ['prolog', 'ql'], ['prolog', 'qpe'], ['prolog', 'kv'],
    ['ql', 'qtr'], ['qtr', 'sfa'], ['qpe', 'sfa'], ['kv', 'sfa'], ['topk', 'sfa'],
    ['sfa', 'ao'], ['ao', 'vup'], ['wo', 'vup'], ['vup', 'vu'], ['vu', 'oq'], ['oq', 'o'], ['ow', 'o'], ['o', 'out']
  ];

  var dsaNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', SFA, 'AscendSparseFlashAttention.forward', '', 0, 0),
    node('w_mla', 'weight', 'MLA weights', '[hidden → q_lora, kv_lora]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '入口两段：weight_dq 是 [hidden → q_lora_rank]，weight_dkv_kr 是 [hidden → kv_lora_rank + qk_rope_head_dim]。weight_uq_qr、weight_uk 在融合内部，各自也是 [入 → 出]。', 1, 0),
    node('prolog', 'fusion', 'npu_mla_prolog_v3', 'ql_nope, q_pe, q_c, kv cache', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', 'Q/KV 投影、RMSNorm、RoPE、W_UK 和 cache 写入收成这一次调用。query_norm 打开时分出 q_c。GLM5.3 样本的外层核是 MlaPrologV3。点开是同一次调用拆开后的内部。q 和 kv 的拆分是 Slice，不单列。', 0, 1),
    node('ql', 'tensor', 'ql_nope', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '', 0, 2),
    node('qtr', 'op', 'transpose', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._q_proj_and_k_up_proj', 'ql_nope 的转置。A5 的 TransposeBatchMatMul 自己带 perm，这份样本没有单独的 Transpose 核。', 0, 3),
    node('qpe', 'tensor', 'q_pe', '[T, local_heads, qk_rope_head_dim]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '', 1, 2),
    node('kv', 'cache', 'kv cache', '[blocks, block, 1, 656]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', 'A5 主 KV 是打包页：k_nope 512 + k_pe 128 + scale 16。ScatterPaCache 写入，KvQuantSparseFlashAttention 再按 topk 读。', 2, 2),
    node('qc', 'tensor', 'q_c', '[T, q_lora_rank]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', '只供给外挂的 Indexer，不进 sparse flash。', 3, 1),
    node('wk', 'weight', 'wk_weights_proj', '[hidden → 128 + 32]', IDX, 'AscendSFAIndexer.forward_k', '一次 GEMM 投出 k_li（128）和 indexer weights（32）。量化关掉，走 F.linear。', 4, 0),
    node('wkk', 'op', 'F.linear', '[T, 160]', LIN, 'torch.ops.vllm.unquantized_gemm', 'forward_k 里的 wk_weights_proj(hidden)。A5 是 MatMulV3，[T, hidden] → [T, 160]，160 = 128 + 32。k_li 取前 128 维。同名的另一路 MatMulV3 是后面的 Hadamard [T, 128] × [128, 128]。', 4, 1),
    node('knw', 'weight', 'k_norm', '[128 → 128]', IDX, 'AscendSFAIndexer.forward_k', 'Indexer K 的 LayerNorm gamma。', 5, 2),
    node('knorm', 'op', 'F.layer_norm', '[T, 128]', IDX, 'AscendSFAIndexer.forward_k', 'k_li = self.k_norm(k_li)。在 K 侧 RoPE 之前。', 4, 2),
    node('wkw', 'op', 'F.linear', '[T, 32]', LIN, 'torch.ops.vllm.unquantized_gemm', 'hidden_states 和 k_hidden_states 不是同一张量时，forward 再调用一次 wk_weights_proj，只取 indexer weights。这份样本里它在 wq_b 前面。', 5, 3),
    node('wqb', 'weight', 'wq_b', '[q_lora → 32 × 128]', IDX, 'AscendSFAIndexer.forward', '把 q_c 投成 q_li。量化开启。', 3, 2),
    node('qmm', 'op', 'npu_quant_matmul', '[T, 32 × 128]', W8, 'torch_npu.npu_quant_matmul', 'wq_b(q_c)。q_c 已经带 MX scale，直接做 QuantBatchMatmulV3。', 3, 4),
    node('qrope', 'op', 'rope_forward_triton_siso', '[T, 32, 128]', IDX, 'rope_forward_triton_siso', 'AscendSFAIndexer.forward 里对 q_li 做 RoPE。A5 核是 _triton_rope_siso，输入 [T, 32, 128]。', 3, 5),
    node('qquant', 'op', 'npu_dynamic_quant', '[T × 32, 128]', IDX, 'AscendSFAIndexer._quantize_li_tensor', 'RoPE 之后。Hadamard 是同名 MatMulV3，[T × 32, 128] × [128, 128]，再 DynamicQuantV2。Indexer 读回 [T, 32, 128]。', 3, 6),
    node('krope', 'op', 'rope_forward_triton_siso', '[T, 1, 128]', IDX, 'rope_forward_triton_siso', 'AscendSFAIndexer.forward_k 里对 k_li 做 RoPE。A5 核是 _triton_rope_siso，形状 [T, 1, 128]。', 4, 3),
    node('kquant', 'op', 'npu_dynamic_quant', '[T, 128]', IDX, 'AscendSFAIndexer._quantize_li_tensor', 'K 侧 RoPE 之后。Hadamard 是 MatMulV3，[T, 128] × [128, 128]，再 DynamicQuantV2。和 Q 侧是同一个核。', 4, 4),
    node('qli', 'tensor', 'q_li', '[T, 32, 128]', IDX, 'AscendSFAIndexer.forward', 'RoPE 之后的 indexer Q。index_n_heads = 32，index_head_dim = 128。直接送进 npu_lightning_indexer。', 3, 6),
    node('kli', 'tensor', 'k_li', '[T, 1, 128]', IDX, 'AscendSFAIndexer.forward_k', 'k_norm 和 RoPE 之后的 indexer K。', 4, 4),
    node('kcache', 'cache', 'kv cache', '[blocks, block, 1, 128]', IDX, 'AscendSFAIndexer.write_cache', 'ScatterPaCache 按 slot 写入 Indexer 的 k_cache。A5 写入 [T, 1, 128]，页形状 [blocks, block, 1, 128]。', 4, 5),
    node('li', 'op', 'npu_quant_lightning_indexer', '[T, 1, 2048]', DEV, 'DeviceOperator.indexer_select_post_process', 'A5 是 torch_npu.npu_quant_lightning_indexer。输入 q [T, 32, 128]、k 页 [blocks, block, 1, 128]，输出 [T, 1, 2048]。', 3, 7),
    node('topk', 'tensor', 'topk_indices', '[T, 1, 2048]', DEV, 'DeviceOperator.indexer_select_post_process', '写进 topk_indices_buffer，后面 shared SFA 层直接复用。A5 读到的是 [T, 1, 2048]。', 3, 8),
    node('sfa', 'op', 'npu_kv_quant_sparse_flash_attention', '[T, local_heads, kv_lora_rank]', DEV, 'DeviceOperator.execute_sparse_flash_attention_process', '与 SFA 层同一个 KvQuantSparseFlashAttention，topk 从旁边的 Indexer 汇入。', 0, 4),
    node('ao', 'tensor', 'attn_out', '[T, local_heads, kv_lora_rank]', SFA, 'AscendSparseFlashAttention._execute_sparse_flash_attention_process', '', 0, 5),
    node('wo', 'weight', 'W_UV', '[kv_lora_rank → v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', '', 1, 5),
    node('vup', 'op', 'npu_transpose_batchmatmul', '[T, local_heads, v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', 'A5 核是 TransposeBatchMatMul，输出 [T, local_heads, v_head_dim]，再 reshape 成 [T, local_heads × v_head_dim]。', 0, 6),
    node('vu', 'tensor', 'v', '[T, local_heads × v_head_dim]', SFA, 'AscendSparseFlashAttention._v_up_proj', '', 0, 7),
    node('ow', 'weight', 'o_proj', '[local_heads × v_head_dim → hidden]', W8S, 'AscendW8A8LinearMethod.apply', '输出投影的 Linear 权重。', 1, 9),
    node('oq', 'op', 'npu_dynamic_mx_quant', '[T, local_heads × v_head_dim]', W8, 'torch_npu.npu_dynamic_mx_quant', 'o_proj 的激活量化。A5 是 DynamicMxQuant，量化后的矩阵乘是 QuantBatchMatmulV3。o_proj 这份样本走 QuantMatmulV5，输入 [T, 16384]，输出 [T, hidden]。', 0, 8),
    node('o', 'op', 'npu_quant_matmul', '[T, hidden]', W8S, 'AscendW8A8LinearMethod.apply', '_finalize_o_proj 里是 self.o_proj(attn_output)。先 npu_quantize，再这一次 npu_quant_matmul。', 0, 9),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', SFA, 'AscendSparseFlashAttention.forward', '', 0, 10)
  ];
  var dsaEdges = [
    ['h', 'prolog'], ['w_mla', 'prolog'],
    ['prolog', 'ql'], ['prolog', 'qpe'], ['prolog', 'kv'], ['prolog', 'qc'],
    ['ql', 'qtr'], ['qtr', 'sfa'],
    ['qc', 'qmm'], ['wqb', 'qmm'], ['qmm', 'qrope'], ['qrope', 'qquant'], ['qquant', 'qli'],
    ['wk', 'wkk'], ['wkk', 'knorm'], ['knw', 'knorm'], ['knorm', 'krope'], ['krope', 'kquant'], ['kquant', 'kli'],
    ['wk', 'wkw'], ['wkw', 'li'],
    ['qli', 'li'], ['kli', 'kcache'], ['kcache', 'li'], ['li', 'topk'],
    ['qpe', 'sfa'], ['kv', 'sfa'], ['topk', 'sfa'],
    ['sfa', 'ao'], ['ao', 'vup'], ['wo', 'vup'], ['vup', 'vu'], ['vu', 'oq'], ['oq', 'o'], ['ow', 'o'], ['o', 'out']
  ];

  var liNodes = [
    node('qc', 'tensor', 'q_c', '[T, q_lora_rank]', SFA, 'AscendSparseFlashAttention._sfa_preprocess_prolog_v3', 'query_norm 打开时才有。只供给外挂 Indexer，不进 sparse flash。', 0, 0),
    node('wk', 'weight', 'wk_weights_proj', '[hidden → 128 + 32]', IDX, 'AscendSFAIndexer.forward_k', '一次 GEMM 投出 k_li（128）和 indexer weights（32）。量化关掉，走 F.linear。', 1, 0),
    node('wkk', 'op', 'F.linear', '[T, 160]', LIN, 'torch.ops.vllm.unquantized_gemm', 'forward_k 里的 wk_weights_proj(hidden)。A5 是 MatMulV3，[T, hidden] → [T, 160]。同名的另一路是 Hadamard。', 1, 1),
    node('knw', 'weight', 'k_norm', '[128 → 128]', IDX, 'AscendSFAIndexer.forward_k', 'Indexer K 的 LayerNorm gamma。', 2, 2),
    node('knorm', 'op', 'F.layer_norm', '[T, 128]', IDX, 'AscendSFAIndexer.forward_k', 'k_li = self.k_norm(k_li)。A5 核是 LayerNormV4，输入 [T, 128]。', 1, 2),
    node('krope', 'op', 'rope_forward_triton_siso', '[T, 1, 128]', IDX, 'rope_forward_triton_siso', 'K 侧 RoPE。A5 核是 _triton_rope_siso。', 1, 3),
    node('kquant', 'op', 'npu_dynamic_quant', '[T, 128]', IDX, 'AscendSFAIndexer._quantize_li_tensor', 'K 侧 RoPE 之后的 DynamicQuantV2。Hadamard 是同名 MatMulV3。', 1, 4),
    node('kli', 'tensor', 'k_li', '[T, 1, 128]', IDX, 'AscendSFAIndexer.forward_k', '量化之后的 indexer K。', 1, 5),
    node('kcache', 'cache', 'kv cache', '[blocks, block, 1, 128]', IDX, 'AscendSFAIndexer.write_cache', 'ScatterPaCache 写入 Indexer k_cache。A5 页形状 [blocks, block, 1, 128]。', 1, 6),
    node('wkw', 'op', 'F.linear', '[T, 32]', LIN, 'torch.ops.vllm.unquantized_gemm', 'hidden_states 和 k_hidden_states 不是同一张量时再跑一次 wk_weights_proj，只取 indexer weights。A5 同样是 MatMulV3。', 2, 5),
    node('wqb', 'weight', 'wq_b', '[q_lora → 32 × 128]', IDX, 'AscendSFAIndexer.forward', '把 q_c 投成 q_li。', 0, 1),
    node('qmm', 'op', 'npu_quant_matmul', '[T, 32 × 128]', W8, 'torch_npu.npu_quant_matmul', 'wq_b(q_c)。q_c 已带 MX scale，直接 QuantBatchMatmulV3。', 0, 2),
    node('qrope', 'op', 'rope_forward_triton_siso', '[T, 32, 128]', IDX, 'rope_forward_triton_siso', 'Q 侧 RoPE。A5 核是 _triton_rope_siso，形状 [T, 32, 128]。', 0, 3),
    node('qquant', 'op', 'npu_dynamic_quant', '[T × 32, 128]', IDX, 'AscendSFAIndexer._quantize_li_tensor', 'RoPE 之后的 DynamicQuantV2。量化前 Hadamard 把 Q 展成 [T × 32, 128]。', 0, 4),
    node('qli', 'tensor', 'q_li', '[T, 32, 128]', IDX, 'AscendSFAIndexer.forward', '量化后再 view 回 [T, 32, 128]，送进 QuantLightningIndexer。', 0, 5),
    node('li', 'op', 'npu_quant_lightning_indexer', '[T, 1, 2048]', DEV, 'DeviceOperator.indexer_select_post_process', 'A5 是 npu_quant_lightning_indexer，输出 [T, 1, 2048]。', 0, 6),
    node('topk', 'tensor', 'topk_indices', '[T, 1, 2048]', DEV, 'DeviceOperator.indexer_select_post_process', '写入 topk_indices_buffer。A5 形状是 [T, 1, 2048]。', 0, 7)
  ];
  var liEdges = [
    ['qc', 'qmm'], ['wqb', 'qmm'], ['qmm', 'qrope'], ['qrope', 'qquant'], ['qquant', 'qli'],
    ['wk', 'wkk'], ['wkk', 'knorm'], ['knw', 'knorm'], ['knorm', 'krope'], ['krope', 'kquant'], ['kquant', 'kli'],
    ['wk', 'wkw'], ['wkw', 'li'],
    ['qli', 'li'], ['kli', 'kcache'], ['kcache', 'li'], ['li', 'topk']
  ];

  var ffnNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', '前 3 层后半，W8A8 dynamic。', 0, 0),
    node('gudq', 'op', 'npu_dynamic_mx_quant', '[T, hidden]', W8, 'torch_npu.npu_dynamic_mx_quant', 'gate_up_proj 之前的激活量化。A5 核是 DynamicMxQuant。', 0, 1),
    node('wgu', 'weight', 'gate_up_proj', '[hidden → 3072]', W8, 'AscendW8A8DynamicLinearMethod.apply', '配置 intermediate_size = 12288。A5 这张卡上 gate_up 是 3072。', 1, 2),
    node('gu', 'op', 'npu_quant_matmul', '[T, 3072]', W8, 'AscendW8A8DynamicLinearMethod.apply', 'QuantBatchMatmulV3。输出 [T, 3072]。', 0, 2),
    node('swiglu', 'op', 'npu_swiglu', '[T, 1536]', ACT, 'AscendSiluAndMul.forward', 'A5 核是 SwiGlu。这张卡上 [T, 3072] → [T, 1536]。前 3 层才有单独的 SwiGlu。', 0, 3),
    node('downdq', 'op', 'npu_dynamic_mx_quant', '[T, 1536]', W8, 'torch_npu.npu_dynamic_mx_quant', 'down_proj 之前。A5 核是 DynamicMxQuant。', 0, 4),
    node('wd', 'weight', 'down_proj', '[intermediate → hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', '', 1, 5),
    node('down', 'op', 'npu_quant_matmul', '[T, hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', '吃上面的 npu_dynamic_quant。', 0, 5),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', '这一层的第一个返回值，MLP 的输出。还没和 residual 相加。', 0, 6),
    node('res', 'tensor', 'residual', '[T, hidden]', PATCH, '_patched_forward', '第 1 层进来时 residual 是空的，把 Embedding 的 hidden_states 抄成第一份。之后每一层收到的都是上一层交回来的这份和。本层 MLP 还没加进去。', 1, 6)
  ];
  var ffnEdges = [
    ['h', 'gudq'], ['gudq', 'gu'], ['wgu', 'gu'], ['gu', 'swiglu'], ['swiglu', 'downdq'], ['downdq', 'down'], ['wd', 'down'], ['down', 'out']
  ];

  var moeNodes = [
    node('h', 'tensor', 'hidden_states', '[T, hidden]', ROUTER, 'AscendFusedMoERouter._compute_routing', '第 4 层起的后半段。', 0, 0),
    node('wg', 'weight', 'gate.weight', '[hidden → num_experts]', ROUTER, 'AscendFusedMoE._apply_router_linear', '有 weight_fp32 时给 F.linear 用。', 1, 0),
    node('glinear', 'op', 'F.linear', '[T, num_experts]', MOE, 'AscendFusedMoE._apply_router_linear', 'gate(hidden_states)。A5 是 MatMulV3，[T, hidden] × [256, hidden] → [T, 256]。同名的另一路 MatMulV3 是 Indexer 的 F.linear。', 0, 1),
    node('topk', 'op', 'moe_gating_top_k', '[T, top_k]; [T, top_k]; [T, num_experts]', DEV, 'torch_npu.npu_moe_gating_top_k', 'A5 核是 MoeGatingTopK。输入 [T, 256]，输出 topk_weights、topk_ids 和一份 [T, 256]。top_k = 8。', 0, 2),
    node('ids', 'tensor', 'topk_ids', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '选中的专家号。dispatch 和 combine 都吃它。', 0, 3),
    node('wts', 'tensor', 'topk_weights', '[T, top_k]', ROUTER, 'AscendFusedMoERouter._compute_routing', '选中专家的权重。combine 按它把专家输出加回 token。', 1, 3),
    node('fuse', 'fusion', 'fused_experts', '[T, hidden]', COMM, 'MoECommMethod.fused_experts', '点开是 npu_moe_distribute_dispatch_v2、npu_grouped_matmul_swiglu_quant、npu_grouped_matmul、npu_moe_distribute_combine_v2。dispatch 和 combine 再点开是 permute、unpermute。enable_fused_mc2 时整段收成一次 DispatchFFNCombine。', 0, 4),
    node('shq', 'op', 'npu_dynamic_mx_quant', '[T, hidden]', W8, 'torch_npu.npu_dynamic_mx_quant', '共享专家 gate_up_proj 之前。A5 核是 DynamicMxQuant。', 0, 9),
    node('shw', 'weight', 'shared gate_up_proj', '[hidden → 512]', W8, 'AscendW8A8DynamicLinearMethod.apply', '共享专家 gate_up。A5 这张卡上是 512，SwigluGroupQuant 之后是 256。', 1, 10),
    node('shgu', 'op', 'npu_quant_matmul', '[T, 512]', W8, 'AscendW8A8DynamicLinearMethod.apply', '共享专家 gate_up。QuantBatchMatmulV3，输出 [T, 512]。', 0, 10),
    node('shsw', 'op', 'npu_swiglu_group_quant', '[T, 256]', ACT, 'torch.ops._C_ascend.npu_swiglu_group_quant', 'A5 核是 SwigluGroupQuant。[T, 512] → [T, 256]，另给 scale。', 0, 11),
    node('shd', 'op', 'npu_dynamic_mx_quant', '[T, 256]', W8, 'torch_npu.npu_dynamic_mx_quant', '共享专家 down_proj 之前。激活已经由 SwigluGroupQuant 量化时，这一步和它是同一段。', 0, 12),
    node('shw2', 'weight', 'shared down_proj', '[moe_intermediate → hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', '共享专家的 down 权重。', 1, 13),
    node('shdn', 'op', 'npu_quant_matmul', '[T, hidden]', W8, 'AscendW8A8DynamicLinearMethod.apply', 'SharedFusedMoE.part2 里的 self.layer.down_proj。', 0, 13),
    node('sadd', 'op', 'torch._foreach_add', '[T, hidden]', MOE, 'AscendFusedMoE.forward', '共享专家输出和 routed 输出相加。A5 核是 ForeachAddList，两边都是 [T, hidden]。', 0, 14),
    node('out', 'tensor', 'hidden_states', '[T, hidden]', COMM, 'MoECommMethod.fused_experts', '这一层的第一个返回值，MLP 的输出。还没和 residual 相加。', 0, 15),
    node('res', 'tensor', 'residual', '[T, hidden]', PATCH, '_patched_forward', '第 1 层进来时 residual 是空的，把 Embedding 的 hidden_states 抄成第一份。之后每一层收到的都是上一层交回来的这份和。本层 MLP 还没加进去。', 1, 15)
  ];
  var moeEdges = [
    ['h', 'glinear'], ['wg', 'glinear'], ['glinear', 'topk'], ['topk', 'ids'], ['topk', 'wts'],
    ['h', 'fuse'], ['ids', 'fuse'], ['wts', 'fuse'],
    ['h', 'shq', 'skirt', 'gutter'], ['shq', 'shgu'], ['shw', 'shgu'], ['shgu', 'shsw'], ['shsw', 'shd'], ['shd', 'shdn'], ['shw2', 'shdn'],
    ['fuse', 'sadd', 'skirt', 'east-d', 0, 980], ['shdn', 'sadd'], ['sadd', 'out']
  ];

  var INSIDE = '这一步收在外面的融合核里，未融合时单独是这个算子。';
  var prologInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hidden]', SFA, 'npu_mla_prolog_v3', '', 1, 0),
      node('qkvq', 'op', 'npu_dynamic_mx_quant', '[T, hidden]', W8, 'torch_npu.npu_dynamic_mx_quant', 'fused_qkv_a_proj 的激活量化。A5 核是 DynamicMxQuant。', 1, 1),
      node('wqkv', 'weight', 'fused_qkv_a_proj', '[hidden → q_lora_rank + kv_lora_rank + qk_rope_head_dim]', SFA, 'AscendW8A8LinearMethod.apply', '一次 Linear。融合权重准备时才切成 weight_dq 和 weight_dkv_kr。', 0, 2),
      node('qkv', 'op', 'npu_quant_matmul', '[T, 2624]', SFA, 'torch_npu.npu_quant_matmul', 'QuantBatchMatmulV3。[T, hidden] → [T, 2624]，2624 = 2048 + 512 + 64。拆开的 Slice 不单列。', 1, 2),
      node('qlora', 'tensor', 'q_lora', '[T, q_lora_rank]', SFA, 'npu_mla_prolog_v3', '从上面一次输出里 Slice 出来的 q 段。', 1, 3),
      node('kvpack', 'tensor', 'kv_lora, k_rope', '[T, kv_lora_rank + qk_rope_head_dim]', SFA, 'npu_mla_prolog_v3', '从上面一次输出里 Slice 出来的 kv 段。', 2, 3),
      node('qrms', 'op', 'npu_rms_norm', '[T, q_lora_rank]', LN, 'torch_npu.npu_rms_norm', INSIDE + 'gamma 是 rmsnorm_gamma_cq，模块名 q_a_layernorm。', 1, 4),
      node('kvcache', 'op', 'npu_rms_norm', '[T, 1, 1, kv_lora_rank]', LN, 'torch_npu.npu_rms_norm', 'custom_kv_rmsnorm_rope 里 k_nope 这一次。profiling 是 RmsNorm，形状 [T, 1, 1, 512]。', 2, 4),
      node('kblk', 'op', 'npu_dynamic_block_quant', '[T, 1, kv_lora_rank]', SFA, 'torch_npu.npu_dynamic_block_quant', '紧接在 npu_rms_norm 后面的另一次调用。profiling 是 DynamicBlockQuant。输入 [T, 1, 512]，量化结果仍是 [T, 1, 512]，scale 是 [T, 1, 4]。', 2, 5),
      node('cat', 'op', 'torch.cat', '[T, 656]', SFA, 'AscendSparseFlashAttention._store_parallel_kv', 'k_nope [T, 512]、k_pe [T, 128]、scale [T, 16] 拼成 [T, 656]，再交给 ScatterPaCache。', 3, 6),
      node('qc', 'tensor', 'q_c', '[T, q_lora_rank]', SFA, 'npu_mla_prolog_v3', 'query_norm 打开时分给 Lightning Indexer。', 1, 5),
      node('kstore', 'cache', 'kv cache', 'k_nope, k_pe', SFA, 'torch_npu.npu_kv_rmsnorm_rope_cache', '写入分页 KV cache。k_nope 进 kv_cache[0]，k_pe 进 kv_cache[1]。sparse flash 按 topk 从这里读。', 3, 8),
      node('rcache', 'op', 'scatter_cache', '[T, 1, 656]', SFA, 'DeviceOperator.scatter_cache', 'A5 核是 ScatterPaCache。打包后的 [T, 1, 656] 写入主 KV 页 [blocks, block, 1, 656]。', 3, 7),
      node('wuq', 'weight', 'weight_uq_qr', '[q_lora_rank → local_heads × qk_head_dim]', SFA, 'AscendSparseFlashAttention._process_weights_for_fused_prolog_v3', 'q_proj 的权重，NZ。乘完再拆成 q_nope 和 q_rope。', 0, 7),
      node('uq', 'op', 'npu_dynamic_mx_quant', '[T, q_lora_rank]', W8, 'torch_npu.npu_dynamic_mx_quant', 'q_proj 的激活量化。A5 是 DynamicMxQuant，[T, 2048] 配 scale [T, 32, 2]。', 1, 7),
      node('qup', 'op', 'npu_quant_matmul', '[T, 16384]', SFA, 'torch_npu.npu_quant_matmul', INSIDE + 'QuantBatchMatmulV3。[T, 2048] → [T, 16384]，16384 = 64 × 256。再切成 q_nope 192 和 q_rope 64。', 1, 8),
      node('qnope', 'tensor', 'q_nope', '[T, local_heads, qk_nope_head_dim]', SFA, 'npu_mla_prolog_v3', '', 0, 9),
      node('wuk', 'weight', 'weight_uk', '[qk_nope_head_dim → kv_lora_rank]', SFA, 'AscendSparseFlashAttention._process_weights_for_fused_prolog_v3', 'W_UK_T。把 q_nope 从 qk_nope_head_dim 投到 kv_lora_rank。', 1, 9),
      node('qrope', 'tensor', 'q_rope', '[T, local_heads, qk_rope_head_dim]', SFA, 'npu_mla_prolog_v3', '', 2, 9),
      node('uk', 'op', 'npu_transpose_batchmatmul', '[T, local_heads, kv_lora_rank]', SFA, 'torch_npu.npu_transpose_batchmatmul', 'A5 和 V 升维是同一个 TransposeBatchMatMul。[T, local_heads, 192] × [local_heads, 192, 512] → [T, local_heads, 512]。', 0, 10),
      node('qroper', 'op', 'npu_interleave_rope', '[T, local_heads, 1, qk_rope_head_dim]', SFA, 'torch_npu.npu_interleave_rope', '代码是 npu_interleave_rope。A5 核是 RotaryPositionEmbedding，Q 是 [T, 64, 1, 64]，K 是 [T, 1, 1, 64]。', 2, 10),
      node('ql', 'tensor', 'ql_nope', '[T, local_heads, kv_lora_rank]', SFA, 'npu_mla_prolog_v3', '', 0, 11),
      node('qpe', 'tensor', 'q_pe', '[T, local_heads, qk_rope_head_dim]', SFA, 'npu_mla_prolog_v3', '', 2, 11)
    ],
    edges: [
      ['h', 'qkvq'], ['qkvq', 'qkv'], ['wqkv', 'qkv'],
      ['qkv', 'qlora'], ['qlora', 'qrms'], ['qrms', 'qc'], ['qc', 'uq'], ['uq', 'qup'], ['wuq', 'qup'],
      ['qup', 'qnope'], ['qup', 'qrope'], ['qnope', 'uk'], ['wuk', 'uk'], ['uk', 'ql'],
      ['qrope', 'qroper'], ['qroper', 'qpe'],
      ['qkv', 'kvpack'], ['kvpack', 'kvcache'], ['kvcache', 'kblk'],
      ['kblk', 'cat'], ['cat', 'rcache'], ['rcache', 'kstore']
    ]
  };
  var moeDispInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hidden]', DISP, 'token_dispatch', '', 0, 0),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', DISP, 'token_dispatch', '', 1, 0),
      node('perm', 'op', 'npu_moe_token_permute', '[T × top_k, hidden]', DISP, 'torch_npu.npu_moe_init_routing_v2', 'A5 路径上的第一段 permute。MoeInitRoutingV2，[T, hidden] 和 [T, 8] 展开成 [T × top_k, hidden]，另给一份 [T × top_k] 的行号。', 0, 1),
      node('exp0', 'tensor', 'sorted_hidden_states', '[T × top_k, hidden]', DISP, 'npu_moe_init_routing_v2', '', 0, 2),
      node('scale', 'tensor', 'mx_scale', '[n, 96, 2]', DISP, 'npu_moe_init_routing_v3', 'DynamicMxQuant 给 hidden 的 scale。V3 和展开后的 token 一起吃。', 1, 2),
      node('perm3', 'op', 'npu_moe_init_routing_v3', '[n, hidden]', DISP, 'torch_npu.npu_moe_init_routing_v2', 'A5 路径上紧接着的第二个核。MoeInitRoutingV3，输入是已经展开的 [n, hidden]、[n, 1] 和 MX scale [n, 96, 2]。', 0, 3),
      node('out', 'tensor', 'sorted_hidden_states', '[n, hidden]', DISP, 'npu_moe_init_routing_v3', '', 0, 4)
    ],
    edges: [
      ['h', 'perm'], ['ids', 'perm'], ['perm', 'exp0'],
      ['exp0', 'perm3'], ['scale', 'perm3', 'down', '', 56], ['perm3', 'out']
    ]
  };
  var moeCombInner = {
    nodes: [
      node('h', 'tensor', 'permuted_tokens', '[T × top_k, hidden]', DISP, 'token_combine', '', 0, 0),
      node('wts', 'tensor', 'topk_weights', '[T, top_k]', DISP, 'token_combine', '', 1, 0),
      node('unperm', 'op', 'npu_moe_token_unpermute', '[T, hidden]', DISP, 'torch_npu.npu_moe_token_unpermute', 'A5 路径上的 unpermute。MoeFinalizeRoutingV2，[T × top_k, hidden]、行号和 [T, 8] 的权重收回 [T, hidden]。', 0, 1),
      node('out', 'tensor', 'hidden_states', '[T, hidden]', DISP, 'token_combine', '', 0, 2)
    ],
    edges: [['h', 'unperm'], ['wts', 'unperm'], ['unperm', 'out']]
  };
  var moeInner = {
    nodes: [
      node('h', 'tensor', 'hidden_states', '[T, hidden]', COMM, 'MoECommMethod.fused_experts', '', 0, 0),
      node('ids', 'tensor', 'topk_ids', '[T, top_k]', COMM, 'MoECommMethod.fused_experts', 'dispatch 和 combine 都吃它。', 1, 0),
      node('disp', 'fusion', 'npu_moe_distribute_dispatch_v2', '[T × top_k, hidden]', DISP, 'TokenDispatcherWithMC2.token_dispatch', 'MC2 是这一次调用。AllGather 的 token_dispatch 不走这个核，点开是 permute。', 0, 1),
      node('exp', 'tensor', 'sorted_hidden_states', '[T × top_k, hidden]', DISP, 'token_dispatch', 'permute 展开后的 token。', 0, 2),
      node('w1', 'weight', 'expert w1', '[hidden → 2 × moe_intermediate]', EXP, 'AscendW8A8DynamicLinearMethod.apply_gmm1_act_quant', 'w13。gate 和 up 在这一份权重里。', 1, 2),
      node('gmm1', 'op', 'npu_grouped_matmul_swiglu_quant', '[n, moe_intermediate]', EXP, 'AscendW8A8DynamicLinearMethod.apply_gmm1_act_quant', 'supports_fused_activation 时这一次核做完第一段 GEMM、SwiGLU 和量化。输出 [n, 2048] 和 scale [n, 32, 2]。', 0, 3),
      node('act', 'tensor', 'expert_act', '[n, moe_intermediate]', EXP, 'apply_gmm1_act_quant', '', 0, 4),
      node('w2', 'weight', 'expert w2', '[moe_intermediate → hidden]', EXP, 'AscendW8A8DynamicLinearMethod.apply_gmm2', '', 1, 4),
      node('gmm2', 'op', 'npu_grouped_matmul', '[n, hidden]', EXP, 'AscendW8A8DynamicLinearMethod.apply_gmm2', 'GroupedMatmul。[n, 2048] → [n, hidden]。', 0, 5),
      node('mid', 'tensor', 'mlp_output', '[n, hidden]', EXP, 'apply_gmm2', '', 0, 6),
      node('wts', 'tensor', 'topk_weights', '[T, top_k]', COMM, 'MoECommMethod.fused_experts', 'combine 按它加权。', 1, 6),
      node('comb', 'fusion', 'npu_moe_distribute_combine_v2', '[T, hidden]', DISP, 'TokenDispatcherWithMC2.token_combine', 'MC2 是这一次调用。AllGather 的 token_combine 不走这个核，点开是 unpermute。', 0, 7),
      node('out', 'tensor', 'hidden_states', '[T, hidden]', COMM, 'MoECommMethod.fused_experts', '', 0, 8)
    ],
    edges: [
      ['h', 'disp'], ['ids', 'disp', 'down', '', 70],
      ['disp', 'exp'], ['exp', 'gmm1'], ['w1', 'gmm1'], ['gmm1', 'act'],
      ['act', 'gmm2'], ['w2', 'gmm2'], ['gmm2', 'mid'],
      ['mid', 'comb'], ['wts', 'comb'], ['comb', 'out']
    ]
  };

  function attachInner(list, id, inner) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) list[i].inner = inner;
  }
  attachInner(sfaNodes, 'prolog', prologInner);
  attachInner(dsaNodes, 'prolog', prologInner);
  attachInner(moeInner.nodes, 'disp', moeDispInner);
  attachInner(moeInner.nodes, 'comb', moeCombInner);
  attachInner(moeNodes, 'fuse', moeInner);

  // profile 是 kernel_details 的 Name，一律写成数组。同一算子在不同样本里名字略有差别时放进同一个数组，当前样本的名字放前面。
  // 卡片 name 仍是代码里的算子名。样本里没有单独核的算子不填。
  var PROF_QMM = [
    'aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3',
    'aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3'
  ];
  var PROF_MM = [
    'aclnnMatmul_MatMulCommon_MatMulV2',
    'aclnnMatmul_MatMulV3Common_MatMulV3',
    'aclnnMm_MatMulV3Common_MatMulV3'
  ];
  var PROF_MM_GATE = [
    'aclnnMatmul_MatMulCommon_MatMulV2',
    'aclnnMm_MatMulV3Common_MatMulV3',
    'aclnnMatmul_MatMulV3Common_MatMulV3'
  ];
  var PROF_LN = [
    'aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3',
    'aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4'
  ];
  var PROF_QUANT = [
    'aclnnAscendQuantV3_AscendQuantV2Aicore_AscendQuantV2',
    'aclnnDynamicQuantV2_DynamicQuant_DynamicQuant',
    'aclnnDynamicQuantV2_DynamicQuantV2_DynamicQuantV2',
    'DynamicMxQuant'
  ];
  var PROF_TBMM = [
    'batch_matmul_transpose',
    'aclnnBatchMatMul_BatchMatMulNd_BatchMatMulV2',
    'aclnnTransposeBatchMatMul_TransposeBatchMatMul_TransposeBatchMatMul'
  ];
  var PROF_ROPE = [
    'InterleaveRope',
    'aclnnRotaryPositionEmbedding_RotaryPositionEmbedding_RotaryPositionEmbedding'
  ];
  var PROF_SFA = ['SparseFlashAttention', 'KvQuantSparseFlashAttention'];
  var PROF_LI = ['LightningIndexer', 'QuantLightningIndexer'];
  var PROF_SCATTER = [
    'aclnnScatterNdUpdate_ScatterNdUpdateAiCore_ScatterNdUpdate',
    'ReshapeAndCacheNdKernel',
    'ScatterPaCache'
  ];
  var PROF_GMM1 = [
    'aclnnGroupedMatmulSwigluQuantWeightNzV2_GroupedMatmulSwigluQuantV2_GroupedMatmulSwigluQuantV2',
    'aclnnGroupedMatmulSwigluQuantWeightNZ_GroupedMatmulSwigluQuant_GroupedMatmulSwigluQuant'
  ];
  var PROF_GMM2 = ['aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul'];
  function setProfile(list, id, profile) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) list[i].profile = profile;
  }
  setProfile(sfaNodes, 'prolog', ['MlaPrologV3']);
  setProfile(dsaNodes, 'prolog', ['MlaPrologV3']);
  setProfile(sfaNodes, 'sfa', PROF_SFA);
  setProfile(sfaNodes, 'vup', PROF_TBMM);
  setProfile(sfaNodes, 'o', PROF_QMM);
  setProfile(dsaNodes, 'li', PROF_LI);
  setProfile(dsaNodes, 'sfa', PROF_SFA);
  setProfile(dsaNodes, 'vup', PROF_TBMM);
  setProfile(dsaNodes, 'o', PROF_QMM);
  setProfile(dsaNodes, 'kcache', PROF_SCATTER);
  setProfile(liNodes, 'li', PROF_LI);
  setProfile(sfaNodes, 'oq', PROF_QUANT);
  setProfile(dsaNodes, 'oq', PROF_QUANT);
  setProfile(liNodes, 'wkk', PROF_MM);
  setProfile(liNodes, 'wkw', PROF_MM);
  setProfile(liNodes, 'knorm', PROF_LN);
  setProfile(liNodes, 'qquant', PROF_QUANT);
  setProfile(liNodes, 'kquant', PROF_QUANT);
  setProfile(liNodes, 'qmm', PROF_QMM);
  setProfile(liNodes, 'qrope', ['_triton_rope_siso']);
  setProfile(liNodes, 'krope', ['_triton_rope_siso']);
  setProfile(liNodes, 'kcache', PROF_SCATTER);
  setProfile(dsaNodes, 'wkk', PROF_MM);
  setProfile(dsaNodes, 'wkw', PROF_MM);
  setProfile(dsaNodes, 'knorm', PROF_LN);
  setProfile(dsaNodes, 'qquant', PROF_QUANT);
  setProfile(dsaNodes, 'kquant', PROF_QUANT);
  setProfile(dsaNodes, 'qmm', PROF_QMM);
  setProfile(dsaNodes, 'qrope', ['_triton_rope_siso']);
  setProfile(dsaNodes, 'krope', ['_triton_rope_siso']);
  setProfile(moeNodes, 'glinear', PROF_MM_GATE);
  setProfile(ffnNodes, 'gudq', PROF_QUANT);
  setProfile(ffnNodes, 'gu', PROF_QMM);
  setProfile(ffnNodes, 'swiglu', ['SwiGlu']);
  setProfile(ffnNodes, 'downdq', PROF_QUANT);
  setProfile(ffnNodes, 'down', PROF_QMM);
  setProfile(moeNodes, 'topk', ['MoeGatingTopK', 'aclnnMoeGatingTopK_MoeGatingTopK_MoeGatingTopK']);
  setProfile(moeNodes, 'fuse', ['DispatchFFNCombine']);
  setProfile(moeNodes, 'shq', PROF_QUANT);
  setProfile(moeNodes, 'shgu', PROF_QMM);
  setProfile(moeNodes, 'shsw', ['SwiGlu', 'SwigluGroupQuant']);
  setProfile(moeNodes, 'shd', PROF_QUANT);
  setProfile(moeNodes, 'shdn', PROF_QMM);
  setProfile(moeNodes, 'sadd', ['aclnnAdd_AddAiCore_Add', 'aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList']);
  setProfile(prologInner.nodes, 'qkvq', PROF_QUANT);
  setProfile(prologInner.nodes, 'qkv', PROF_QMM);
  setProfile(prologInner.nodes, 'uq', PROF_QUANT);
  setProfile(prologInner.nodes, 'qrms', ['RmsNorm']);
  setProfile(prologInner.nodes, 'kvcache', ['RmsNorm']);
  setProfile(prologInner.nodes, 'kblk', ['DynamicBlockQuant']);
  setProfile(prologInner.nodes, 'qup', PROF_QMM);
  setProfile(prologInner.nodes, 'uk', PROF_TBMM);
  setProfile(prologInner.nodes, 'qroper', PROF_ROPE);
  setProfile(prologInner.nodes, 'cat', ['aclnnCat_ConcatD_ConcatD']);
  setProfile(prologInner.nodes, 'rcache', PROF_SCATTER);
  setProfile(moeDispInner.nodes, 'perm', ['aclnnMoeTokenPermute_MoeInitRoutingV2_MoeInitRoutingV2']);
  setProfile(moeDispInner.nodes, 'perm3', ['aclnnMoeInitRoutingV3_MoeInitRoutingV3_MoeInitRoutingV3']);
  setProfile(moeInner.nodes, 'disp', ['MoeDistributeDispatchV3', 'MoeDistributeDispatchV2', 'MoeDistributeDispatchV2Mc2AicpuKernel']);
  setProfile(moeInner.nodes, 'gmm1', PROF_GMM1);
  setProfile(moeInner.nodes, 'gmm2', PROF_GMM2);
  setProfile(moeInner.nodes, 'comb', ['MoeDistributeCombineV3', 'MoeDistributeCombineV2', 'MoeDistributeCombineV2Mc2AicpuKernel']);
  setProfile(moeCombInner.nodes, 'unperm', ['aclnnMoeTokenUnpermute_MoeFinalizeRoutingV2_MoeFinalizeRoutingV2', 'MoeTokenUnpermute']);
  setProfile(sfaNodes, 'qtr', ['aclnnContiguous_TransposeAiCore_Transpose']);
  setProfile(dsaNodes, 'qtr', ['aclnnContiguous_TransposeAiCore_Transpose']);

  function pushLayers(layers, n, attn, mlp, title) {
    for (var i = 0; i < n; i++) layers.push({ attn: attn, mlp: mlp, title: title });
  }

  var layers = [];
  pushLayers(layers, 3, 'dsa', 'ffn', 'DSA + FFN');
  for (var c = 0; c < 18; c++) {
    pushLayers(layers, 3, 'sfa', 'moe', 'SFA + MoE');
    pushLayers(layers, 1, 'dsa', 'moe', 'DSA + MoE');
  }
  pushLayers(layers, 3, 'sfa', 'moe', 'SFA + MoE');

  var graph = {
    source: '算子顺序来自 /root/vllm-ascend 的 AscendGlmMoeDsaForCausalLM forward。版本线 0.30。',
    remark: 'Slice、Cast、Fill、AsStrided 是形状变换，不单独画成算子。',
    shapeTerms: [
      { key: 'T', text: '这一步的 token 数。Prefill 是本步序列长度，decode 通常每个请求是 1。' },
      { key: 'hidden', text: 'hidden_size，GLM5.2 / 5.3 是 6144。' },
      { key: 'local_heads', text: '本卡的 query 头数。模型 num_attention_heads = 64，张量并行后再切开。' },
      { key: 'kv_lora_rank', text: 'MLA 压缩后的 KV 宽度，配置值 512。' },
      { key: 'q_lora_rank', text: 'Q 的低秩宽度，配置值 2048。' },
      { key: 'qk_rope_head_dim', text: '每个头里做 RoPE 的那一段，配置值 64。' },
      { key: 'qk_nope_head_dim', text: '每个头里不做 RoPE 的那一段，配置值 192。' },
      { key: 'qk_head_dim', text: 'qk_nope_head_dim 加 qk_rope_head_dim，配置值 256。' },
      { key: 'v_head_dim', text: 'V 每个头的宽度，配置值 256。' },
      { key: 'intermediate', text: '前 3 层稠密 FFN 的配置中间宽度，intermediate_size = 12288。' },
      { key: '3072', text: 'A5 这张卡上稠密 FFN 的 gate_up 宽度。SwiGlu 输入 [T, 3072]，输出 [T, 1536]。' },
      { key: '1536', text: 'A5 这张卡上稠密 FFN 的 SwiGlu 输出宽度。' },
      { key: '2624', text: 'fused_qkv_a_proj 的输出宽度：q_lora 2048 + kv_lora 512 + qk_rope 64。' },
      { key: '16384', text: 'q_proj 的输出宽度，local_heads × qk_head_dim = 64 × 256。o_proj 的输入也是这个宽度。' },
      { key: '656', text: '主 KV 打包宽度：k_nope 512 + k_pe 128 + scale 16。' },
      { key: 'blocks', text: '分页 KV 的 page 个数。这份样本读注意力时是 3701。' },
      { key: 'block', text: '每个 KV page 的 token 数。这份样本是 128。和 index_head_dim 的 128 不是同一个量。' },
      { key: '160', text: 'Indexer wk 一次 GEMM 的输出宽度，128 维 k_li 再拼 32 维 weights。' },
      { key: '512', text: '共享专家 gate_up 在这张卡上的宽度。SwigluGroupQuant 把它收成 256。' },
      { key: 'moe_intermediate', text: '路由专家 FFN 的中间宽度，moe_intermediate_size = 2048。GroupedMatmulSwigluQuantV2 的输出就是这个宽度。' },
      { key: 'top_k', text: '每个 token 选中的专家数，num_experts_per_tok = 8。' },
      { key: 'num_experts', text: '路由专家总数，n_routed_experts = 256。' },
      { key: 'vocab', text: '词表大小，vocab_size = 154880。' },
      { key: 'n', text: '按专家派发之后的行数。一个 token 会复制到它选中的每个专家上，所以通常大于 T。' },
      { key: '2048', text: 'index_topk。Lightning Indexer 为每个 token 选出的历史位置个数。' },
      { key: '128', text: 'index_head_dim。Indexer 每个头的宽度，q_li 和 k_li 都是这个宽度。' },
      { key: '32', text: 'index_n_heads。Indexer 的 query 头数。wk 里的 128 + 32 是 k_li 的宽度再拼上 indexer weights。' },
      { key: '1', text: 'Indexer 的 K 只有 1 个头。' },
      { key: '2', text: 'gate 和 up 拼在同一张量里，所以这一维是两倍中间宽度。' }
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
        title: 'SFA + FFN',
        from: 0,
        to: 2,
        note: '3 层同构，都会跑 LI',
        attn: 'sfa',
        li: 'all',
        mlp: 'ffn'
      },
      {
        title: 'SFA + MoE',
        from: 3,
        to: 77,
        note: '75 层同构，每四层只有一层跑 LI',
        attn: 'sfa',
        li: 'some',
        mlp: 'moe'
      }
    ],
    layers: layers,
    modules: {
      sfa: {
        label: 'SFA',
        title: 'Sparse Flash Attention',
        summary: '没有本层 Indexer 权重，复用共享 top-k，再做 sparse flash。',
        nodes: sfaNodes,
        edges: sfaEdges
      },
      li: {
        label: 'LI',
        title: 'Lightning Indexer',
        summary: '外挂在 SFA 旁边。q_c 产出 q_li 直接进 top-k 核；k_li 先写入 Indexer 的 kv cache，核再从 cache 读。',
        nodes: liNodes,
        edges: liEdges
      },
      dsa: {
        label: 'DSA',
        title: 'Lightning Indexer + Sparse Flash Attention',
        summary: '本层建 Indexer，算出 top-k，再做同一条 sparse flash。',
        nodes: dsaNodes,
        edges: dsaEdges
      },
      ffn: {
        label: 'FFN',
        title: 'QuantMatmul FFN',
        summary: '前 3 层的稠密 FFN。A5 是 DynamicMxQuant、QuantBatchMatmulV3 和 SwiGlu。',
        nodes: ffnNodes,
        edges: ffnEdges
      },
      moe: {
        label: 'MoE',
        title: 'GatingTopK + GroupedMatmul',
        summary: 'MoeGatingTopK 之后进 fused_experts。A5 路径是 MoeInitRoutingV2、MoeInitRoutingV3、GroupedMatmulSwigluQuantV2、GroupedMatmul、MoeFinalizeRoutingV2。前两段在 dispatch 里，收回在 combine 里。',
        nodes: moeNodes,
        edges: moeEdges
      },
      resid: {
        label: 'Residual',
        title: 'Residual',
        summary: '每层两次残差 norm。有 residual 时 bias 是 npu_add_rms_norm_bias 的参数，不在这个核后面再画 Add。',
        nodes: [
          node('hprev', 'tensor', 'hidden_states', '[T, hidden]', PATCH, '_patched_forward', '上一层 MLP 的输出。第 1 层这里是 Embedding 的输出。', 0, 0),
          node('rprev', 'tensor', 'residual', '[T, hidden]', PATCH, '_patched_forward', '上一层交回的 residual。第 1 层进来时是空的，层内把它抄成 Embedding 的 hidden_states。', 1, 0),
          node('ninw', 'weight', 'input_layernorm', '[hidden → hidden]', LN, 'AscendRMSNorm', '注意力前 RMSNorm 的 gamma，按元素乘，宽度不变。', 2, 1),
          node('nin', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendRMSNorm.forward_oot', '层入口。L1 没有 residual，这一次是 npu_rms_norm，profiling 是 RmsNorm。L2 起调用 npu_add_rms_norm_bias，profiling 是 AddRmsNormBias，上一层 MLP 输出在这个核里加进 residual。bias 也是这个核的参数。', 1, 1),
          node('ninb', 'weight', 'input_layernorm.bias', '[hidden → hidden]', LN, 'AscendRMSNorm', '量化描述里带 norm.bias 时才有。送进 npu_add_rms_norm_bias，不另落 Add。', 2, 2),
          node('npostw', 'weight', 'post_attention_layernorm', '[hidden → hidden]', LN, 'AscendRMSNorm', '注意力后 RMSNorm 的 gamma，按元素乘，宽度不变。', 2, 3),
          node('npost', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendRMSNorm.forward_oot', '注意力后一定带着 residual，调用 npu_add_rms_norm_bias。profiling 是 AddRmsNormBias，也是 FFN 或 MoE 的起点。bias 在这个核里加上，residual 绕过 MLP 交到层尾。', 1, 3),
          node('npostb', 'weight', 'post_attention_layernorm.bias', '[hidden → hidden]', LN, 'AscendRMSNorm', '量化描述里带 norm.bias 时才有。送进 npu_add_rms_norm_bias，不另落 Add。', 2, 4)
        ],
        edges: [
          ['hprev', 'nin'], ['rprev', 'nin'], ['ninw', 'nin'], ['ninb', 'nin'],
          ['nin', 'npost'], ['npostw', 'npost'], ['npostb', 'npost']
        ]
      },
      embed: {
        label: 'Embedding',
        title: 'Embedding',
        summary: '前处理：Index 取出 token id，词表切分时做掩码，GatherV2 查表，再把范围外的行填成 0。',
        nodes: [
          node('idx', 'op', 'Index', '[T]', RUN, 'torch.index_select', '前处理。从 batch 的 token 表里取出本步 id。设备核 aclnnIndex，在查表之前。', 0, 0),
          node('ids', 'tensor', 'input_ids', '[T]', PATCH, '_patched_forward', '本步 token id。', 0, 1),
          node('ge', 'op', 'GreaterEqual', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '词表切分时的范围掩码。input >= 本卡词表起点。单卡整表不做这一步。', 0, 2),
          node('lt', 'op', 'Less', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', 'input < 本卡词表终点。', 0, 3),
          node('land', 'op', 'LogicalAnd', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '两端比较合成 vocab_mask。', 0, 4),
          node('sub', 'op', 'Sub', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '把 id 减去本卡词表起点。', 0, 5),
          node('mul', 'op', 'Mul', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '掩码乘上偏移后的 id，范围外变成 0。', 0, 6),
          node('lnot', 'op', 'LogicalNot', '[T]', VEMB, 'AscendVocabParallelEmbedding._mask_input_for_vocab_range', '函数返回 input_, ~vocab_mask。~ 落到 LogicalNot，作为查表后 masked_fill_ 的掩码。tp_size 为 1 时没有这一步。', 1, 4),
          node('ew', 'weight', 'embed_tokens', '[vocab → hidden]', VEMB, 'AscendVocabParallelEmbedding', '词表权重，按 vocab 维切到各卡。', 2, 7),
          node('emb', 'op', 'GatherV2', '[T, hidden]', VEMB, 'UnquantizedEmbeddingMethod.embedding', '查表。调用是 F.embedding，设备核是 GatherV2（aclnnEmbedding）。', 0, 7),
          node('mfill', 'op', 'MaskedFill', '[T, hidden]', VEMB, 'AscendVocabParallelEmbedding._forward_standard', 'output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)。把别的卡词表上的行填成 0。tp_size 为 1 时直接返回查表结果。', 1, 8),
          node('eh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendVocabParallelEmbedding.forward', '查表并掩掉范围外的行，送进第 1 层的 input_layernorm。', 1, 9)
        ],
        edges: [
          ['idx', 'ids'], ['ids', 'ge'], ['ge', 'lt'], ['lt', 'land'], ['land', 'sub'], ['sub', 'mul'],
          ['mul', 'emb'], ['ew', 'emb', 'left'], ['land', 'lnot', 'right'], ['emb', 'mfill'], ['lnot', 'mfill'], ['mfill', 'eh']
        ]
      },
      fnorm: {
        label: 'Final Norm',
        title: 'Final Norm',
        summary: '两个输入都是 L78 的返回值。残差和 bias 都在 npu_add_rms_norm_bias 里完成。',
        nodes: [
          node('nh', 'tensor', 'L78 hidden_states', '[T, hidden]', PATCH, '_patched_forward', '最后一层 layer() 的第一个返回值，是这一层 MLP 的输出。这一支还没加回残差。', 0, 0),
          node('nr', 'tensor', 'L78 residual', '[T, hidden]', PATCH, '_patched_forward', '最后一层 layer() 的第二个返回值。从第 1 层起每层都把残差带出来，MLP 这一支要到这里才加回去。', 1, 0),
          node('ng', 'weight', 'norm', '[hidden → hidden]', LN, 'AscendRMSNorm', 'model.norm 的 gamma，按元素乘，宽度不变。', 2, 0),
          node('nn', 'op', 'npu_add_rms_norm_bias', '[T, hidden]', LN, 'AscendRMSNorm.forward_oot', 'self.norm(hidden_states, residual) 走到这里，调用 torch.ops._C_ascend.npu_add_rms_norm_bias。设备核是 AddRmsNormBias。bias 是这次调用的参数。', 1, 1),
          node('nb', 'weight', 'norm.bias', '[hidden → hidden]', LN, 'AscendRMSNorm', '量化描述里带 norm.bias 时才有。送进 npu_add_rms_norm_bias，不另落 Add。', 2, 2),
          node('no', 'tensor', 'hidden_states', '[T, hidden]', PATCH, '_patched_forward', '加完残差和 RMSNorm，送给 LM head。', 1, 3)
        ],
        edges: [
          ['nh', 'nn'], ['nr', 'nn'], ['ng', 'nn'], ['nb', 'nn'], ['nn', 'no']
        ]
      },
      lmhead: {
        label: 'LM Head',
        title: 'LM Head',
        summary: '最后一个 PP rank 把隐状态投到词表，greedy 采样再做一次 ArgMax。',
        nodes: [
          node('lh', 'tensor', 'hidden_states', '[T, hidden]', VEMB, 'AscendLogitsProcessor._apply_head', 'final norm 的输出。', 0, 0),
          node('lw', 'weight', 'lm_head', '[hidden → vocab]', VEMB, 'ParallelLMHead', '词表方向切分的输出权重。', 1, 0),
          node('lg', 'op', 'F.linear', '[T, vocab]', VEMB, 'AscendLogitsProcessor._apply_head', '默认 quant_method 是 UnquantizedEmbeddingMethod，apply 就是 NPU 上的 F.linear。lm_head 被量化时改走 npu_quant_matmul。', 0, 1),
          node('lo', 'tensor', 'logits', '[T, vocab]', VEMB, 'AscendLogitsProcessor._get_logits', '词表 logit。', 0, 2),
          node('am', 'op', 'ArgMaxV2', '[T]', SAMP, 'AscendSampler.greedy_sample', '后处理。greedy 采样是 logits.argmax。profiling 里设备核是 ArgMaxV2，主模型在它这里结束。这份 GLM 样本是 PP 前 20 层，ArgMax 在最后一张卡。', 0, 3),
          node('tok', 'tensor', 'next_token', '[T]', SAMP, 'AscendSampler.greedy_sample', '采样得到的 token id。', 0, 4)
        ],
        edges: [
          ['lh', 'lg'], ['lw', 'lg'], ['lg', 'lo'], ['lo', 'am'], ['am', 'tok']
        ]
      }
    }
  };

  graph.layout = function (sec, api) {
    var mods = this.modules;
    var attnKey = sec.attn;
    var attn = mods[attnKey];
    var mlp = mods[sec.mlp];
    var li = sec.li ? mods.li : null;
    var resid = mods.resid;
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
    function addPair(id, a, b, modId, x, yy) {
      var w = 256;
      add(id, 'weight', a, modId, x, yy, w, 86, a.name);
      var n = api.scene.nodes[api.scene.nodes.length - 1];
      n.lines = [a.name, b.name];
      n.h = 86;
      n.peers = [a, b];
    }

    var xQ = 540;
    var xK = 830;
    var wQ = 140;
    var wK = 150;
    var y = 8;
    add('h-prev', 'tensor', rec(resid, 'hprev'), 'resid', cx(CX - 120, W), y, W, H);
    add('r-prev', 'tensor', rec(resid, 'rprev'), 'resid', cx(CX + 120, W), y, W, H);
    link('h-prev', 'n-in');
    link('r-prev', 'n-in');
    y += 108;
    add('n-in', 'op', rec(resid, 'nin'), 'resid', cx(CX, 250), y, 250, H);
    addPair('n-in-w', rec(resid, 'ninw'), rec(resid, 'ninb'), 'resid', 432, y);
    link('n-in-w', 'n-in', 'left');
    link('n-in', 'a-h');
    y += 132;
    add('a-w', 'weight', rec(attn, 'w_mla'), attnKey, cx(CX - 120, W), y, W, H);
    add('a-h', 'tensor', rec(attn, 'h'), attnKey, cx(CX + 120, W), y, W, H);
    if (li) add('a-wk', 'weight', rec(li, 'wk'), 'li', xK, y, wK, H);
    link('a-w', 'a-prolog', 'down', 'src');
    link('a-h', 'a-prolog', 'down', 'src');
    y += 108;
    add('a-prolog', 'fusion', rec(attn, 'prolog'), attnKey, cx(CX, 280), y, 280, H);
    if (li) {
      add('a-qc', 'tensor', rec(li, 'qc'), 'li', xQ, y, wQ, H);
      add('a-wkk', 'op', rec(li, 'wkk'), 'li', xK, y, wK, H);
      link('a-prolog', 'a-qc', 'right');
      link('a-h', 'a-wkk', 'down', '', 0, 14);
      link('a-wk', 'a-wkk');
      link('a-wk', 'a-wkw', 'skirt', '', 755, 0);
      link('a-qc', 'a-qmm', 'down', 'src');
    }
    y += 108;
    add('a-ql', 'tensor', rec(attn, 'ql'), attnKey, 36, y, W, H);
    add('a-qpe', 'tensor', rec(attn, 'qpe'), attnKey, 198, y, W, H);
    add('a-kv', 'cache', rec(attn, 'kv'), attnKey, 360, y, W, H);
    link('a-prolog', 'a-ql', 'down', '', -70);
    link('a-prolog', 'a-qpe', 'down');
    link('a-prolog', 'a-kv', 'down', '', 70);
    link('a-ql', 'a-qtr');
    link('a-qpe', 'a-sfa', 'down', 'src');
    link('a-kv', 'a-sfa', 'down', 'src');
    if (li) {
      link('a-wkk', 'a-knorm', 'skirt', '', 812, 16);
      y += 108;
      add('a-wqb', 'weight', rec(li, 'wqb'), 'li', xQ, y, wQ, H);
      add('a-knw', 'weight', rec(li, 'knw'), 'li', xK, y, wK, H);
      link('a-wqb', 'a-qmm');
      link('a-knw', 'a-knorm');
      y += 108;
      add('a-qmm', 'op', rec(li, 'qmm'), 'li', xQ, y, wQ, H);
      add('a-knorm', 'op', rec(li, 'knorm'), 'li', xK, y, wK, H);
      link('a-qmm', 'a-qrope');
      link('a-knorm', 'a-krope');
      y += 108;
      add('a-qrope', 'op', rec(li, 'qrope'), 'li', xQ, y, wQ, H);
      add('a-krope', 'op', rec(li, 'krope'), 'li', xK, y, wK, H);
      link('a-qrope', 'a-qquant');
      link('a-krope', 'a-kquant');
      y += 108;
      add('a-qquant', 'op', rec(li, 'qquant'), 'li', xQ, y, wQ, H);
      add('a-kquant', 'op', rec(li, 'kquant'), 'li', xK, y, wK, H);
      link('a-qquant', 'a-qli');
      link('a-kquant', 'a-kli');
      y += 108;
      add('a-qli', 'tensor', rec(li, 'qli'), 'li', xQ, y, wQ, H);
      add('a-kli', 'tensor', rec(li, 'kli'), 'li', xK, y, wK, H);
      link('a-qli', 'a-li', 'down', 'src');
      link('a-kli', 'a-kcache');
      y += 108;
      add('a-kcache', 'cache', rec(li, 'kcache'), 'li', xK, y, wK, H);
      add('a-wkw', 'op', rec(li, 'wkw'), 'li', 696, y, 118, H);
      link('a-kcache', 'a-li');
      link('a-wkw', 'a-li');
      y += 108;
      add('a-li', rec(li, 'li').kind, rec(li, 'li'), 'li', xQ, y, xK + wK - xQ, H);
      link('a-li', 'a-topk');
    }
    y += 108;
    add('a-qtr', 'op', rec(attn, 'qtr'), attnKey, 36, y, 200, H);
    link('a-qtr', 'a-sfa');
    y += 108;
    add('a-sfa', 'op', rec(attn, 'sfa'), attnKey, 36, y, 474, H);
    add('a-topk', 'tensor', li ? rec(li, 'topk') : rec(attn, 'topk'), li ? 'li' : attnKey, li ? xK : 560, y, W, H);
    link('a-topk', 'a-sfa', 'left');
    link('a-sfa', 'a-ao');
    y += 108;
    add('a-ao', 'tensor', rec(attn, 'ao'), attnKey, cx(CX - 120, W), y, W, H);
    add('a-wo', 'weight', rec(attn, 'wo'), attnKey, cx(CX + 120, W), y, W, H);
    link('a-ao', 'a-vup');
    link('a-wo', 'a-vup');
    y += 108;
    add('a-vup', 'op', rec(attn, 'vup'), attnKey, cx(CX, 230), y, 230, H);
    link('a-vup', 'a-vu');
    y += 108;
    add('a-vu', 'tensor', rec(attn, 'vu'), attnKey, cx(CX, W), y, W, H);
    link('a-vu', 'a-oq');
    y += 108;
    add('a-oq', 'op', rec(attn, 'oq'), attnKey, cx(CX, 220), y, 220, H);
    link('a-oq', 'a-o');
    y += 108;
    add('a-o', 'op', rec(attn, 'o'), attnKey, cx(CX - 120, 220), y, 220, H);
    add('a-ow', 'weight', rec(attn, 'ow'), attnKey, cx(CX + 150, W), y, W, H);
    link('a-ow', 'a-o', 'left');
    link('a-o', 'n-post');
    y += 108;
    add('n-post', 'op', rec(resid, 'npost'), 'resid', cx(CX, 250), y, 250, H);
    addPair('n-post-w', rec(resid, 'npostw'), rec(resid, 'npostb'), 'resid', 432, y);
    link('n-post-w', 'n-post', 'left');
    link('n-post', 'm-h', 'down', 'low');
    y += 132;

    if (sec.mlp === 'moe') {
      add('m-h', 'tensor', rec(mlp, 'h'), sec.mlp, cx(CX - 120, W), y, W, H);
      add('m-wg', 'weight', rec(mlp, 'wg'), sec.mlp, cx(CX + 120, W), y, W, H);
      link('m-h', 'm-glinear');
      link('m-wg', 'm-glinear');
      y += 108;
      add('m-glinear', 'op', rec(mlp, 'glinear'), sec.mlp, cx(CX, 180), y, 180, H);
      link('m-glinear', 'm-gate');
      y += 108;
      add('m-gate', 'op', rec(mlp, 'topk'), sec.mlp, cx(CX, 210), y, 210, H);
      link('m-gate', 'm-ids');
      link('m-gate', 'm-wts');
      y += 108;
      add('m-ids', 'tensor', rec(mlp, 'ids'), sec.mlp, cx(CX - 120, W), y, W, H);
      add('m-wts', 'tensor', rec(mlp, 'wts'), sec.mlp, cx(CX + 120, W), y, W, H);
      link('m-ids', 'm-fuse', 'down', 'src');
      link('m-wts', 'm-fuse', 'down', 'src');
      link('m-h', 'm-fuse', 'skirt', 'card');
      y += 108;
      add('m-fuse', 'fusion', rec(mlp, 'fuse'), sec.mlp, 70, y, 420, H);
      link('m-h', 'm-shq', 'skirt', 'gutter');
      y += 108;
      add('m-shq', 'op', rec(mlp, 'shq'), sec.mlp, cx(CX, 220), y, 220, H);
      link('m-shq', 'm-shgu');
      y += 108;
      add('m-shgu', 'op', rec(mlp, 'shgu'), sec.mlp, cx(CX - 120, 220), y, 220, H);
      add('m-shw', 'weight', rec(mlp, 'shw'), sec.mlp, cx(CX + 150, W), y, W, H);
      link('m-shw', 'm-shgu', 'left');
      link('m-shgu', 'm-shsw');
      y += 108;
      add('m-shsw', 'op', rec(mlp, 'shsw'), sec.mlp, cx(CX, 180), y, 180, H);
      link('m-shsw', 'm-shd');
      y += 108;
      add('m-shd', 'op', rec(mlp, 'shd'), sec.mlp, cx(CX, 220), y, 220, H);
      link('m-shd', 'm-shdn');
      y += 108;
      add('m-shdn', 'op', rec(mlp, 'shdn'), sec.mlp, cx(CX - 120, 220), y, 220, H);
      add('m-shw2', 'weight', rec(mlp, 'shw2'), sec.mlp, cx(CX + 150, W), y, W, H);
      link('m-shw2', 'm-shdn', 'left');
      link('m-shdn', 'm-sadd');
      link('m-fuse', 'm-sadd', 'skirt', 'east-d', 980);
      y += 108;
      add('m-sadd', 'op', rec(mlp, 'sadd'), sec.mlp, cx(CX, 240), y, 240, H);
      link('m-sadd', 'm-out');
    } else {
      add('m-h', 'tensor', rec(mlp, 'h'), sec.mlp, cx(CX, W), y, W, H);
      link('m-h', 'm-gudq');
      y += 108;
      add('m-gudq', 'op', rec(mlp, 'gudq'), sec.mlp, cx(CX, 220), y, 220, H);
      link('m-gudq', 'm-gu');
      y += 108;
      add('m-gu', 'op', rec(mlp, 'gu'), sec.mlp, cx(CX - 120, 220), y, 220, H);
      add('m-wgu', 'weight', rec(mlp, 'wgu'), sec.mlp, cx(CX + 150, W), y, W, H);
      link('m-wgu', 'm-gu', 'left');
      link('m-gu', 'm-swiglu');
      y += 108;
      add('m-swiglu', 'op', rec(mlp, 'swiglu'), sec.mlp, cx(CX, W), y, W, H);
      link('m-swiglu', 'm-downdq');
      y += 108;
      add('m-downdq', 'op', rec(mlp, 'downdq'), sec.mlp, cx(CX, 220), y, 220, H);
      link('m-downdq', 'm-down');
      y += 108;
      add('m-down', 'op', rec(mlp, 'down'), sec.mlp, cx(CX - 120, 220), y, 220, H);
      add('m-wd', 'weight', rec(mlp, 'wd'), sec.mlp, cx(CX + 150, W), y, W, H);
      link('m-wd', 'm-down', 'left');
      link('m-down', 'm-out');
    }
    y += 108;
    add('m-out', 'tensor', rec(mlp, 'out'), sec.mlp, cx(CX, W), y, W, H);
    add('m-res', 'tensor', rec(mlp, 'res'), sec.mlp, 36, y, W, H);
    y += H + 28;

    var liMember = {
      'a-qc': 1, 'a-wk': 1, 'a-wqb': 1, 'a-wkk': 1, 'a-wkw': 1, 'a-knw': 1, 'a-knorm': 1,
      'a-qquant': 1, 'a-kquant': 1, 'a-qmm': 1, 'a-qrope': 1, 'a-krope': 1, 'a-qli': 1, 'a-kli': 1,
      'a-kcache': 1, 'a-li': 1, 'a-topk': 1
    };
    var attnIds = [];
    var liIds = [];
    var mlpIds = [];
    api.scene.nodes.forEach(function (n) {
      if (liMember[n.id]) liIds.push(n.id);
      else if (n.id.indexOf('a-') === 0) attnIds.push(n.id);
      if (n.id.indexOf('m-') === 0 && n.id !== 'm-out' && n.id !== 'm-res') mlpIds.push(n.id);
    });
    api.frame(attnIds, 'Attention');
    if (li) api.frame(liIds, sec.li === 'some' ? 'Lightning Indexer · 仅 LI 层' : 'Lightning Indexer');
    api.frame(mlpIds, mlp && mlp.label === 'MoE' ? 'MoE' : 'FFN');
    api.residual('n-post', 'm-res', 'top');
    var right = 1040;
    api.scene.nodes.forEach(function (n) {
      right = Math.max(right, n.x + n.w + 24);
    });
    api.scene.width = right;
    api.scene.height = y;
    return api.scene;
  };

  setProfile(graph.modules.resid.nodes, 'nin', ['RmsNorm', 'AddRmsNormBias']);
  setProfile(graph.modules.resid.nodes, 'npost', ['AddRmsNormBias']);
  setProfile(graph.modules.embed.nodes, 'idx', ['aclnnIndex_IndexAiCore_Index']);
  setProfile(graph.modules.embed.nodes, 'ge', ['aclnnGeScalar_GreaterEqual_GreaterEqual']);
  setProfile(graph.modules.embed.nodes, 'lt', ['aclnnLtScalar_LessAiCore_Less']);
  setProfile(graph.modules.embed.nodes, 'land', ['aclnnBitwiseAndTensor_LogicalAndAiCore_LogicalAnd']);
  setProfile(graph.modules.embed.nodes, 'sub', ['aclnnSub_SubAiCore_Sub', 'aclnnSubs_SubAiCore_Sub']);
  setProfile(graph.modules.embed.nodes, 'mul', ['aclnnMul_MulAiCore_Mul', 'aclnnMuls_MulAiCore_Mul']);
  setProfile(graph.modules.embed.nodes, 'emb', ['aclnnEmbedding_EmbeddingAiCore_Embedding', 'aclnnEmbedding_GatherV2AiCore_GatherV2']);
  setProfile(graph.modules.embed.nodes, 'lnot', ['aclnnBitwiseNot_LogicalNotAiCore_LogicalNot']);
  setProfile(graph.modules.embed.nodes, 'mfill', ['aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill']);
  setProfile(graph.modules.fnorm.nodes, 'nn', ['AddRmsNormBias']);
  setProfile(graph.modules.lmhead.nodes, 'lg', PROF_MM);
  setProfile(graph.modules.lmhead.nodes, 'am', ['aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2']);

  var models = root.PAE_VLLM_MODELS || (root.PAE_VLLM_MODELS = []);
  models.push({
    id: 'glm5',
    label: 'GLM5.2 / GLM5.3',
    versions: [{ id: '0.30', graph: 'dsa' }],
    graphs: { dsa: graph }
  });
})(typeof window !== 'undefined' ? window : globalThis);
