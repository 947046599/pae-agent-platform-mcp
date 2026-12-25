/* kv_calculator.js — KV 计算器查询桥(get_context / estimate / apply)。
 * 查询层文件。计算仍走页内 KVC.evaluate;本文件只暴露给 PA.query.register('memory')。
 * get_context/estimate 只读;apply 读取数据(显式参数 + Profiling 上下文)并
 * 传输给页内计算器预填表单、触发 kvcache 分析(页面可见),同时同步返回结果。
 */
(function (global) {
  "use strict";

  function mergeOverrides(input, args, app) {
    if (!args || typeof args !== "object") return input;
    var serving = Object.assign({}, input.serving || {});
    var tpChanged = Boolean(args.tp && Math.trunc(args.tp) !== Math.trunc(serving.tp || 0));
    var npusChanged = Boolean(args.num_npus && Math.trunc(args.num_npus) !== Math.trunc(input.num_npus || 0));
    if (args.tp) serving.tp = Math.trunc(args.tp);
    if (args.dp) {
      serving.dp = Math.trunc(args.dp);
    } else if ((tpChanged || npusChanged) && serving.dp != null) {
      // 未显式传 dp 但改了 tp 或 num_npus 时，清掉表单继承的 dp 交由引擎按 world÷(TP×PP) 重算
      delete serving.dp;
    }
    if (args.max_model_len) serving.max_model_len = Math.trunc(args.max_model_len);
    if (args.max_num_seqs) serving.max_num_seqs = Math.trunc(args.max_num_seqs);
    if (args.max_num_batched_tokens) serving.max_num_batched_tokens = Math.trunc(args.max_num_batched_tokens);
    if (args.gpu_memory_utilization) serving.gpu_memory_utilization = Number(args.gpu_memory_utilization);
    if (args.num_speculative_tokens != null) serving.num_speculative_tokens = Math.trunc(args.num_speculative_tokens);
    if (args.pp || args.pipeline_parallel_size) serving.pipeline_parallel_size = Math.trunc(args.pp || args.pipeline_parallel_size);
    if (args.pp_layer_partition) serving.pp_layer_partition = args.pp_layer_partition;
    // EP 覆盖与表单同口径:0=无专家并行(按 TP 切分);正数原样(引擎校验整除 DP×TP)
    if (args.ep != null && args.ep !== "" && isFinite(Number(args.ep))) {
      var epA = Math.trunc(Number(args.ep));
      if (epA === 0) {
        serving.enable_expert_parallel = false;
        serving.ep = Math.trunc(serving.tp || 1);
      } else if (epA > 0) {
        serving.enable_expert_parallel = true;
        serving.ep = epA;
      }
    } else if ((tpChanged || npusChanged) && app && app.state && app.state.epAuto) {
      delete serving.ep;
    }
    if (args.tp || args.dp || args.pp || args.pipeline_parallel_size || args.ep != null
        || args.max_model_len || args.max_num_seqs || args.max_num_batched_tokens
        || args.gpu_memory_utilization || args.num_speculative_tokens != null || npusChanged) {
      input.serving = serving;
    }
    if (args.num_npus) input.num_npus = Math.trunc(args.num_npus);
    if (args.input_len) input.input_len = Math.trunc(args.input_len);
    if (args.output_len != null) input.output_len = Math.trunc(args.output_len);
    if (args.quantization) input.quantization = String(args.quantization);
    if (args.device_type) input.device_type = String(args.device_type);
    // chat 模板：仅当同时给出「原始」input_len 时启用（引擎会 +83/+4）。
    // 表单的 input_len 已折算过模板增量，单独传 chat_template 会重复加，故忽略。
    if (args.chat_template && args.input_len != null) {
      input.chat_template = String(args.chat_template);
    }
    // 并行或 spec 参数覆盖时，从已缓存 checkpoint 张量重切片得到对应每卡权重
    if (app && typeof app.resliceCachedWeightGb === "function"
        && (args.tp || args.ep != null || args.num_speculative_tokens != null
            || args.enable_dsa_cp !== undefined || args.num_npus || args.dp)) {
      var effTp = Math.max(1, Math.trunc(serving.tp || 1));
      var devUtil = global.KVC && global.KVC.device;
      var dies = devUtil ? devUtil.diesPerCard(devUtil.normalizeDeviceFamily(input.device_type || "")) : 1;
      var world = Math.max(1, Math.trunc(input.num_npus || 1)) * dies;
      var pp = Math.max(1, Math.trunc(serving.pipeline_parallel_size || 1));
      var effDp = serving.dp ? Math.trunc(serving.dp) : Math.max(1, Math.floor(world / (effTp * pp)));
      var effEp = serving.ep ? Math.trunc(serving.ep)
        : (serving.enable_expert_parallel === false ? effTp : effDp * effTp);
      var resliced = app.resliceCachedWeightGb({
        tp: effTp,
        ep: effEp,
        num_speculative_tokens: serving.num_speculative_tokens,
        enable_dsa_cp: args.enable_dsa_cp !== undefined ? args.enable_dsa_cp : input.enable_dsa_cp,
      });
      if (resliced && isFinite(resliced) && resliced > 0) {
        input.checkpoint_weight_gb_per_npu = resliced;
      }
    }
    return input;
  }

  function slim(result, input, error) {
    if (error) return { error: String(error), phase: "evaluate" };
    if (!result) return { error: "尚未完成计算", phase: "empty" };
    var c = result.combinations && result.combinations[0];
    if (!c) return { error: "计算结果为空", phase: "empty" };
    var serving = (input && input.serving) || {};
    var dp = Math.max(1, Math.trunc(c.dp || 1));
    var ec = c.effective_concurrency || null;
    var sw0 = (ec && Array.isArray(ec.sweep) && ec.sweep.length) ? ec.sweep[0] : null;
    var mnsPerRank = Math.max(1, Math.trunc((c.runtime_meta && c.runtime_meta.mns_per_rank) || result.max_num_seqs || 64));
    var mnsTotal = (ec && ec.max_num_seqs != null) ? Math.trunc(ec.max_num_seqs) : (mnsPerRank * dp);
    var blocksFitPerRank = (c.runtime_meta && c.runtime_meta.blocks_fit_per_rank != null)
      ? Math.max(0, Math.trunc(c.runtime_meta.blocks_fit_per_rank))
      : (sw0 ? Math.max(0, Math.floor((Number(sw0.raw_concurrency) || 0) / dp)) : Math.floor((c.max_concurrency_memory || 0) / dp));
    var memoryTotal = blocksFitPerRank * dp;
    var effectiveTotal = sw0 && sw0.effective_concurrency != null
      ? Math.trunc(sw0.effective_concurrency)
      : Math.min(mnsTotal, memoryTotal);
    var steadyEndTotal = (sw0 && sw0.steady_end_concurrency != null)
      ? Math.trunc(sw0.steady_end_concurrency) : effectiveTotal;
    var admissionWave1Total = (sw0 && sw0.admission_wave1_concurrency != null)
      ? Math.trunc(sw0.admission_wave1_concurrency) : effectiveTotal;
    return {
      ok: true,
      caliber: "estimate",
      feasibility: c.runtime_meta && c.runtime_meta.feasibility ? c.runtime_meta.feasibility : undefined,
      warnings: c.runtime_meta && Array.isArray(c.runtime_meta.warnings) ? c.runtime_meta.warnings : [],
      assumptions: {
        model: input && input.model,
        weight_repo: input && input.weight_repo,
        quantization: input && input.quantization,
        device_type: input && input.device_type,
        kv_cache_dtype: c.runtime_meta && c.runtime_meta.kv_cache_dtype
          ? c.runtime_meta.kv_cache_dtype : (input && input.kv_cache_dtype) || "auto",
        num_npus: input && input.num_npus,
        tp: serving.tp,
        input_len: input && input.input_len,
        input_len_effective: result.input_len,
        chat_template: (input && input.chat_template) || "none",
        chat_template_calibrated: result.chat_template_calibrated !== false,
        output_len: input && input.output_len,
        max_model_len: serving.max_model_len || result.max_model_len,
        gpu_memory_utilization: serving.gpu_memory_utilization,
      },
      combo: { dp: c.dp, tp: c.tp, ep: c.ep, label: c.label },
      gib: {
        npu_hbm: result.npu_hbm_gb,
        os_reserved: c.os_reserved_gb,
        free_hbm: c.free_hbm_gb,
        vllm_budget: c.vllm_budget_gb,
        weight_per_rank: c.weight_per_npu_gb,
        peak_activation: c.peak_activation_gb,
        non_torch: c.non_torch_gb,
        npu_graph: c.npu_graph_gb,
        budget_per_rank: c.budget_per_npu_gb,
        auto_budget: c.runtime_meta && c.runtime_meta.auto_budget_gib != null
          ? c.runtime_meta.auto_budget_gib : undefined,
        available_kv: c.available_kv_gb,
      },
      pool: {
        tokens: c.kv_cache_size,
        num_blocks: c.num_blocks,
        usable_blocks: c.num_blocks > 0 ? c.num_blocks - 1 : 0,
        block_size: c.block_size,
        bytes_per_block: c.bytes_per_block,
        kv_bytes_per_token: result.kv_bytes_per_token,
        bytes_per_token: result.kv_bytes_per_token,
        logical_bytes_per_token: result.kv_bytes_per_token,
        max_sequence_tokens: c.single_max_tokens,
        single_max_tokens: c.single_max_tokens,
      },
      concurrency: {
        effective_total: effectiveTotal,
        effective: effectiveTotal,
        effective_per_rank: Math.floor(effectiveTotal / dp),
        steady_end: steadyEndTotal,
        admission_wave1: admissionWave1Total,
        memory_total: memoryTotal,
        memory: memoryTotal,
        memory_per_rank: blocksFitPerRank,
        vllm: c.max_concurrency_vllm,
        max_model_len_vllm: c.max_concurrency_vllm,
        typical: c.max_concurrency_typical,
        max_num_seqs_total: mnsTotal,
        max_num_seqs: mnsTotal,
        max_num_seqs_per_rank: mnsPerRank,
        blocks: {
          admission_required: sw0 && sw0.admission_required_blocks != null ? sw0.admission_required_blocks : (c.admission_required_blocks || c.transient_blocks_runtime || c.per_request_blocks || 0),
          peak_held: sw0 && sw0.peak_held_blocks != null ? sw0.peak_held_blocks : (c.peak_held_blocks_per_request || c.per_request_blocks || 0),
          end_held: sw0 && (sw0.running_held_blocks != null || sw0.steady_blocks != null)
            ? (sw0.running_held_blocks != null ? sw0.running_held_blocks : sw0.steady_blocks)
            : (c.running_held_blocks_per_request || c.steady_blocks_per_request || c.per_request_blocks || 0),
          start_held: sw0 && sw0.start_held_blocks != null ? sw0.start_held_blocks : (c.start_held_blocks_per_request || 0),
          sawtooth_delta: sw0 && sw0.sawtooth_delta != null ? sw0.sawtooth_delta : (c.sawtooth_delta || 0),
        },
        prefill: (c.pd_concurrency && c.pd_concurrency.prefill) ? {
          total: c.pd_concurrency.prefill.total_concurrency,
          per_rank: c.pd_concurrency.prefill.blocks_fit_per_rank,
          admission_blocks: c.pd_concurrency.prefill.admission_required_blocks,
          resident_blocks: c.pd_concurrency.prefill.resident_held_blocks,
          single_max_tokens: c.pd_concurrency.prefill.single_max_tokens,
        } : null,
        decode: (c.pd_concurrency && c.pd_concurrency.decode) ? {
          total: c.pd_concurrency.decode.total_concurrency,
          per_rank: c.pd_concurrency.decode.blocks_fit_per_rank,
          remote_adm_blocks: c.pd_concurrency.decode.remote_adm_blocks,
          peak_held_blocks: c.pd_concurrency.decode.peak_held_blocks,
          token_budget_ref_per_rank: c.pd_concurrency.decode.token_budget_cap_per_rank,
          single_max_tokens: c.pd_concurrency.decode.single_max_tokens,
        } : null,
      },
    };
  }

  if (global.KVC) global.KVC.resultSnapshot = slim;

  function readServicelog(app) {
    if (app && typeof app.readServicelog === "function") {
      try { return app.readServicelog() || { ready: false, params: null }; }
      catch (e) { return { ready: false, params: null }; }
    }
    return { ready: false, params: null };
  }

  function expose() {
    var app = global.KVC && global.KVC.app;
    var evaluate = global.KVC && global.KVC.evaluate;
    if (!app || !evaluate) return false;
    global.PA = global.PA || {};
    var api = {
      get_context: function () {
        var st = app.state || {};
        var input = null;
        try { input = app.buildEffInput(); } catch (e) { input = null; }
        var serving = (input && input.serving) || {};
        return {
          model: (st.currentModel && st.currentModel.name) || (input && input.model) || null,
          quantization: input && input.quantization,
          device_type: input && input.device_type,
          num_npus: input && input.num_npus,
          tp: serving.tp,
          input_len: input && input.input_len,
          output_len: input && input.output_len,
          error: st.error || null,
          hasResult: !!st.result,
          result: st.result ? slim(st.result, input, null) : null,
          profiling: st.profiling || null,
          servicelog: readServicelog(app) || { ready: false, params: null },
        };
      },
      estimate: function (args) {
        var st = app.state || {};
        var input;
        try { input = JSON.parse(JSON.stringify(app.buildEffInput())); }
        catch (e) { return { error: "表单未就绪", phase: "form" }; }
        input = mergeOverrides(input, args, app);
        try {
          var result = evaluate.evaluateFromConfig(JSON.parse(JSON.stringify(input)), {});
          return slim(result, input, null);
        } catch (e) {
          return slim(null, input, st.error || (e && e.message) || e);
        }
      },
      /* 读取相关数据并传输给计算器:kvcache 分析在页面上真实执行(表单预填 + 重算), */
      apply: function (args) {
        var st = app.state || {};
        args = (args && typeof args === "object") ? args : {};
        var data = {};
        var prof = st.profiling || null;
        var useProfiling = args.from === "profiling" || args.source === "profiling"
          || (!args.model && !args.modelId && prof);
        if (useProfiling && prof) {
          data.modelId = prof.modelId;
          data.dp = prof.dp;
          data.tp = prof.tp;
          data.pp = prof.pp;
          data.ep = prof.ep;
          data.pp_layer_partition = prof.pp_layer_partition;
          data.source = prof.source || "profiling";
        }
        if (args.from === "servicelog" || args.source === "servicelog") {
          var logCtx = readServicelog(app);
          if (logCtx && logCtx.ready && logCtx.params) {
            Object.keys(logCtx.params).forEach(function (k) { data[k] = logCtx.params[k]; });
            if (logCtx.name) data.name = logCtx.name;
            if (logCtx.slot) data.slot = logCtx.slot;
            data.source = (useProfiling && prof) ? "servicelog+profiling" : "servicelog";
          }
        }
        Object.keys(args).forEach(function (k) { data[k] = args[k]; });
        var modelHit = true;
        try { modelHit = app.applyData(data); }
        catch (e) { return { error: "预填失败:" + ((e && e.message) || e), phase: "prefill" }; }
        if (data.modelId && !modelHit) {
          return { error: "模型不在内置库:" + data.modelId + "(可在页面粘贴 config.json 后重试)", phase: "model" };
        }
        // 立即同步驱动一次 recompute（命中缓存则当场就绪，未命中则立刻开始权重读取）
        if (typeof app.recompute === "function") app.recompute();
        if (st.weightStatus === "loading") {
          return {
            error: "正在从 ModelScope 读取权重清单，请稍后重试 get_context / estimate",
            phase: "weight_loading",
          };
        }
        var input;
        try { input = JSON.parse(JSON.stringify(app.buildEffInput())); }
        catch (e) { return { error: "表单未就绪", phase: "form" }; }
        input = mergeOverrides(input, args, app);
        try {
          var result = evaluate.evaluateFromConfig(input, {});
          return slim(result, input, null);
        } catch (e) {
          return slim(null, input, (e && e.message) || e);
        }
      },
    };
    global.PA.memory = api;
    var bus = global.PA.query;
    if (bus && typeof bus.register === "function") bus.register("memory", api);
    try {
      var pbus = typeof window !== "undefined" && window.parent && window.parent !== window
        && window.parent.PA && window.parent.PA.query;
      if (pbus && typeof pbus.register === "function") pbus.register("memory", api);
    } catch (e) { /* 独立打开或宿主尚未加载 */ }
    return true;
  }

  function start() {
    expose();
  }
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { expose: expose, mergeOverrides: mergeOverrides, slim: slim };
  }})(typeof globalThis !== "undefined" ? globalThis : window);
