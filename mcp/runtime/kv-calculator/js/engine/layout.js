/* layout.js — 移植自 kv-cache-analyse/scripts/kvcap/layout.py
   block 布局:默认/hybrid GDN block_size 推导 + 每请求 overhead 双口径。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, dget } = KVC.util;

  function resolveBlockLayout(profile, defaults, runtimeSpecTokens, enablePrefixCaching) {
    if (runtimeSpecTokens === undefined) runtimeSpecTokens = 0;
    if (enablePrefixCaching === undefined) enablePrefixCaching = null;
    const hasLinear = Boolean(dget(profile, "has_linear_attention", null));
    const blockSize = Math.trunc(dget(defaults, "kv_block_size", null) || 16);
    const override = dget(defaults, "kv_per_request_overhead_blocks", null);
    const prefixOn = enablePrefixCaching === null ? true : Boolean(enablePrefixCaching);
    const numGroups = Math.trunc(dget(profile, "num_linear_groups", null) || 0);
    const specTokens = Math.trunc(runtimeSpecTokens || 0);
    let overhead, overheadRt, src;
    if (override !== null && override !== undefined) {
      overhead = Math.trunc(override);
      overheadRt = Math.trunc(override);
      src = "memory_defaults_override";
    } else if (hasLinear) {
      const mode = prefixOn ? "align" : "none";
      const statePages = prefixOn ? (2 + specTokens) : (1 + specTokens);
      overhead = numGroups * statePages;
      // RUNTIME 驻留态恒为 groups×(1+spec);align(2+spec)是 sizing 预留
      // (copy-on-write 安全块),只出现在 kvs 日志,不进实际驻留。
      overheadRt = numGroups * (1 + specTokens);
      src = `formula:num_linear_groups(${numGroups})×(${statePages} sizing/${1 + specTokens} runtime) [mamba_cache_mode=${mode}]`;
    } else {
      overhead = 0;
      overheadRt = 0;
      src = "none(non-hybrid)";
    }
    return {
      block_size: blockSize,
      overhead_blocks: overhead,
      overhead_blocks_runtime: overheadRt,
      overhead_source: src,
      has_linear_attention: hasLinear,
      mamba_cache_mode: hasLinear ? (prefixOn ? "align" : "none") : null,
    };
  }

  /** Hybrid GDN 注意力 block_size 推导(Ascend patch_mamba_config 公式)。
   *  返回 [block_size, source, align|null]。 */
  function _mambaSsmDtypeBytes(profile, fallbackBytes) {
    const raw = String(dget(profile, "mamba_ssm_dtype", null) || "").toLowerCase();
    if (raw === "float32" || raw === "fp32" || raw === "f32") return 4;
    if (raw === "bfloat16" || raw === "bf16" || raw === "float16" || raw === "fp16" || raw === "f16") return 2;
    return fallbackBytes;
  }

  function _gcd(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    while (b) { const t = a % b; a = b; b = t; }
    return a || 1;
  }
  function _lcm(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    if (!a || !b) return Math.max(a, b, 1);
    return Math.trunc((a / _gcd(a, b)) * b);
  }

  function resolveHybridBlockSize(profile, tp, defaults, runtimeSpecTokens, kvCacheDtype, opts) {
    if (runtimeSpecTokens === undefined) runtimeSpecTokens = 0;
    const o = opts || {};
    const nvh = dget(profile, "linear_num_value_heads", null);
    const vdim = dget(profile, "linear_value_head_dim", null);
    const kdim = dget(profile, "linear_key_head_dim", null);
    const nkh = dget(profile, "linear_num_key_heads", null);
    const ck = dget(profile, "linear_conv_kernel_dim", null);
    const headDim = dget(profile, "head_dim", null);
    let kvHeads = dget(profile, "num_key_value_heads", null);
    const kvLora = dget(profile, "kv_lora_rank", null);
    const ropeDim = dget(profile, "qk_rope_head_dim", null);
    const isMla = Boolean(kvLora && ropeDim);
    const spec = Math.trunc(runtimeSpecTokens || 0);
    // 允许 ck === 0（如 BailingMoeV2_5ForCausalLM 无 conv1d 状态，仅有 temporal state）
    const hasCk = ck !== null && ck !== undefined;
    if (!(nvh && vdim && kdim && nkh && hasCk && (isMla || (headDim && kvHeads)))) {
      return [Math.trunc(dget(defaults, "kv_block_size", null) || 16),
        "kv_block_size_default(no linear dims, cannot derive)", null];
    }
    tp = Math.max(1, Math.trunc(tp));
    kvHeads = kvHeads ? Math.trunc(kvHeads) : 1;
    const baseDtypeB = parseFloat(dget(defaults, "kv_dtype_bytes_default", null) || 2) || 2;
    const kvDtypeB = KVC.common && KVC.common.kvDtypeBytes
      ? KVC.common.kvDtypeBytes(kvCacheDtype, baseDtypeB) : baseDtypeB;
    // vllm MambaStateDtypeCalculator.gated_delta_net_state_dtype:
    //   conv_state uses model/mamba_cache_dtype (bf16=2B), temporal_state honors mamba_ssm_dtype (e.g. float32=4B).
    const convDtypeB = 2;
    const ssmDtypeB = _mambaSsmDtypeBytes(profile, convDtypeB);
    const ckInt = Math.trunc(ck);
    const convDim = Math.trunc(kdim) * Math.trunc(nkh) * 2 + Math.trunc(vdim) * Math.trunc(nvh);
    const convSize = ckInt > 0
      ? cdiv(convDim, tp) * (ckInt - 1 + spec) * convDtypeB : 0;
    const temporalSize = cdiv(Math.trunc(nvh), tp) * Math.trunc(vdim) * Math.trunc(kdim) * ssmDtypeB;
    // MambaSpec.page_size_bytes = sum of state tensor bytes (kv_cache_interface.py:1021-1024)
    const ssmBlockPage = convSize + temporalSize;
    // FullAttentionSpec / MLAAttentionSpec (block_size=1):
    //   MLA = (kv_lora_rank + qk_rope_head_dim) * kv_dtype_bytes; GQA = 2 * kv_heads_per_rank * head_dim * kv_dtype_bytes
    const attnKvh = Math.max(1, Math.floor(kvHeads / tp));
    const attnTokenKv = isMla
      ? (Math.trunc(kvLora) + Math.trunc(ropeDim)) * kvDtypeB
      : 2 * Math.trunc(headDim) * attnKvh * kvDtypeB;
    // vllm/platforms/interface.py:895-929 (_align_hybrid_block_size):
    //   kernel_block_alignment_size = max(min_supported(Ascend=128), launch_block_size)
    const launchBs = Math.trunc(o.launchBlockSize || 0);
    const K = Math.max(128, launchBs > 0 ? launchBs : 128);
    let blockSize, modeTag;
    if (String(o.mambaCacheMode || "").toLowerCase() === "all") {
      const baseChunk = Math.trunc(o.mambaChunkSize || dget(profile, "mamba_chunk_size", null) || 128);
      const chunkSize = _lcm(baseChunk, K);
      const attnTokensPerState = cdiv(ssmBlockPage, attnTokenKv);
      blockSize = chunkSize * Math.max(1, cdiv(attnTokensPerState, chunkSize));
      modeTag = `all,chunk=${chunkSize}`;
    } else {
      blockSize = K * Math.max(1, cdiv(ssmBlockPage, K * attnTokenKv));
      modeTag = `${K}`;
    }
    const convTag = ckInt > 0 ? "conv+ssm" : "ssm_only";
    // pad_mamba_page_to_attn_page (interface.py:943-953) + shared KV backing (worker.py:725-734):
    // block pool page size equals 1 full-attn group (align = 1.0).
    return [blockSize, `vllm_hybrid_derived(${convTag},K+V,${modeTag})`, 1.0];
  }

  KVC.layout = { resolveBlockLayout, resolveHybridBlockSize };
})(globalThis);
