/* data.js — 内置设备默认参数与模型参数量表（直接维护） */
;(function (global) { "use strict";
  const KVC = (global.KVC = global.KVC || {});
  KVC.DATA = {
 "version": "1",
 "sourceRepo": "D:\\work\\auto_tune\\kv-cache-analyse",
 "sourceCommit": "unknown",
 "contentHash": "25f7482bfaf362ae1e9d1b0a18d138ec6348adfb09539940eb289d21f6094bbd",
 "memoryDefaults": {
  "npu_hbm_gb": 64,
  "os_reserved_gb": 3.5,
  "gpu_memory_utilization": 0.9,

  "os_reserved_gb_by_device": {
   "950DT": 4.25,
   "950PR": 4.25
  },

  "kv_dtype_bytes_default": 2,
  "kv_block_size": 128,
  "kv_per_request_overhead_blocks": null,
  "mtp_num_speculative_tokens": 3,
  "kv_page_alignment_factor": 1.0,

  "v4_unify_pad_factor": 1.0,
  "max_num_seqs_default": 64,
  "prefix_cache_hit_rates": [
   0.0,
   0.1,
   0.2,
   0.3,
   0.4,
   0.5,
   0.6,
   0.7,
   0.8,
   0.9,
   1.0
  ],

  "_notes": {
   "_calibration_removed": "【2026-11 校准值全部删除】peak_activation_gb / peak_activation_gb_v4 / non_torch_gb / v4_non_torch_gb / *_gb_by_device / peak_activation_by_family / log_anchor_* 均已移除。理由:它们取自单次服务化日志,只对那一种 (设备×TP×EP×mnbts×mns×模型) 组合成立,作为通用常数会导致跨配置的预算链错误。现由 js/mem_model.js 的 activationGb() / nonTorchParts() 结构估算,「显存构成」与「KV Cache Memory 预算链」共用同一份结果。",

   "budget_device_total_gb_by_device": "【已退役 2026-09-01】budget 基数统一回归名义链 (npu_hbm − os_reserved) × gpu_memory_utilization（用户指令：不依赖设备读取值，保证跨设备可移植；曾用 a2=60.96 设备上报值，与名义链差 0.46 GiB）。特定设备精确锚定走 CLI --npu-hbm-override（读的是该机 device total）。",

  },

 },
 "paramsTable": {
  "glm-5.1": 744.0,
  "glm-5.1-744b": 744.0,
  "glm-5.2": 744.0,
  "glm-5": 744.0,
  "glm-5.1-106b": 106.0,
  "deepseek-v3.2": 671.0,
  "deepseek-v3": 671.0,
  "deepseek-v4-flash": 284.0,
  "deepseekv4-flash": 284.0,
  "deepseek-v4-flash-284b": 284.0,
  "qwen3.5-0.8b": 0.8,
  "qwen3.5-9b": 9.0,
  "qwen3.5-27b": 27.0,
  "qwen3-32b": 32.0,
  "qwen3.5-35b": 35.0,
  "qwen2.5-72b": 72.0,
  "qwen3.5-122b": 122.0,
  "qwen3.5-397b": 397.0,
  "qwen3.5-397b-a17b": 397.0,
  "minimax-m2.5": 230.0,
  "minimax-m2.5-230b": 230.0,
  "qwen3.8-2.4t-a95b": 2400.0,
  "minimax-m2": 230.0,
  "minimax-m2.1": 230.0,
  "minimax-m2.7": 230.0
 },
 "toolOverrides": {
  "kimi-k2": 140544,
  "kimi-k2.5": 140544,
  "kimi-k2.6": 140544
 }
};
})(globalThis);
