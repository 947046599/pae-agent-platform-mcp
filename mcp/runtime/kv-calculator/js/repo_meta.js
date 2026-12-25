/* repo_meta.js — 权重仓库(owner/repo)的元信息:读 config.json 并推导量化格式。
 *
 * 表单不再手填「量化格式 / 专家量化」,而是跟着所选权重仓库走:
 *   原始仓库(deepseek-ai/Qwen/moonshotai/…)→ config.json 的 quantization_config
 *     (DeepSeek V3/V4 系列为 fp8 + expert_dtype fp4;多数开源模型无量化 → bf16)
 *   Eco-Tech 量化仓库 → config.json 不带量化字段,按仓库名(w4a8 / w8a8 / fp4 …)判定
 * ModelScope resolve 直链开放 CORS,浏览器可直接读;结果按 owner/repo 缓存。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const REF = "master";
  const TIMEOUT_MS = 20000;

  function resolveUrl(owner, repo, file, ref) {
    return `https://modelscope.cn/models/${owner}/${repo}/resolve/${ref || REF}/${file}`;
  }

  const configCache = new Map();   // "owner/repo" → 成功拉取的 config object
  const pendingConfigs = new Map(); // "owner/repo" → Promise<object|null>

  async function req(url) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
    try { return await fetch(url, { signal: ctl.signal }); }
    finally { clearTimeout(timer); }
  }

  function innerConfig(cfg) {
    return (KVC.util && KVC.util.innerConfig) ? KVC.util.innerConfig(cfg) : (cfg || {});
  }

  /** 兼容把 "owner/repo" 整体写进 repo 字段的目录条目。 */
  function parseRepoRef(rawOwner, rawRepo) {
    const r = String(rawRepo || "").trim();
    const o = String(rawOwner || "").trim();
    if (r.includes("/")) {
      const idx = r.indexOf("/");
      return { owner: r.slice(0, idx), repo: r.slice(idx + 1) };
    }
    return { owner: o, repo: r };
  }

  function fetchConfig(owner, repo) {
    const key = `${owner}/${repo}`;
    if (configCache.has(key)) return Promise.resolve(configCache.get(key));
    if (pendingConfigs.has(key)) return pendingConfigs.get(key);
    const p = (async () => {
      try {
        const res = await req(resolveUrl(owner, repo, "config.json"));
        if (!res.ok) return null;
        const cfg = await res.json();
        if (cfg && typeof cfg === "object") configCache.set(key, cfg);
        return cfg;
      } catch (e) {
        return null;
      } finally {
        pendingConfigs.delete(key);
      }
    })();
    pendingConfigs.set(key, p);
    return p;
  }

  /** 量化格式(bf16/w8a8/w4a8/fp8/fp4)与专家量化:{ quant, expertDtype }。 */
  function quantFromConfig(cfg) {
    if (!cfg) return { quant: null, expertDtype: null };
    const inner = innerConfig(cfg);
    const qc = inner.quantization_config || cfg.quantization_config || null;
    const method = qc ? String(qc.quant_method || qc.quant_type || qc.fmt || "").toLowerCase() : "";
    const expert = String(inner.expert_dtype || (qc && qc.expert_dtype) || "").toLowerCase();
    let quant = null;
    if (/fp4|mxfp4|nvfp4|w4a4/.test(method)) quant = "fp4";
    else if (/w4a8|int4|4bit/.test(method)) quant = "w4a8";
    else if (/w8a8|int8|8bit/.test(method)) quant = "w8a8";
    else if (/fp8/.test(method)) quant = "fp8";
    // 只有 config 明确声明了量化方式(原始官方权重)才采信 expert_dtype;
    // Eco-Tech 量化仓库的 config 常把原始 expert_dtype 原样带过来(如 0731-w8a8
    // 实际全量 W8A8_DYNAMIC),按仓库量化格式为准(跟随,不单独覆盖)。
    const expertDtype = quant
      ? (expert === "fp4" ? "fp4" : (expert === "fp8" ? "fp8" : null))
      : null;
    return { quant: quant, expertDtype: expertDtype };
  }

  /** 仓库名 → 量化格式(Eco-Tech 量化仓库的配置不带 quantization_config)。 */
  function quantFromRepoName(repo) {
    const n = String(repo || "").toLowerCase();
    if (/w4a4|mxfp4|nvfp4|fp4/.test(n)) return "fp4";
    if (/w4a8/.test(n)) return "w4a8";
    if (/w8a8/.test(n)) return "w8a8";
    if (/fp8/.test(n)) return "fp8";
    return "bf16";
  }

  function normalizeQuant(q) {
    const s = String(q || "").toLowerCase();
    if (!s) return null;
    if (s === "bf16" || s === "bfloat16") return "bf16";
    if (s.indexOf("fp4") === 0 || s.indexOf("w4a4") === 0 || s.indexOf("mxfp4") === 0) return "fp4";
    if (s.indexOf("fp8") === 0) return "fp8";
    if (s.indexOf("w8a8") === 0) return "w8a8";
    if (s.indexOf("w4a8") === 0) return "w4a8";
    return null;
  }

  /** config 里是否带 MTP / DSpark 权重(决定 spec 方式的可选项)。 */
  function capsFromConfig(cfg) {
    if (!cfg) return { mtp: false, dspark: false };
    const inner = innerConfig(cfg);
    const mtpLayers = Number(inner.num_nextn_predict_layers
      || inner.mtp_num_hidden_layers || inner.num_mtp_layers || 0);
    const dspark = Boolean(
      (Array.isArray(inner.dspark_target_layer_ids) && inner.dspark_target_layer_ids.length)
      || inner.dspark_block_size || inner.dspark_markov_rank);
    return { mtp: mtpLayers > 0, dspark: dspark };
  }

  /** 解析某个权重仓库:config 优先,其次目录/仓库名给出的量化。 */
  async function describe(owner, repo, fallbackQuant) {
    const cfg = await fetchConfig(owner, repo);
    const fromCfg = quantFromConfig(cfg);
    const quant = fromCfg.quant || normalizeQuant(fallbackQuant) || quantFromRepoName(repo);
    return {
      owner: owner, repo: repo, quant: quant, expertDtype: fromCfg.expertDtype,
      caps: capsFromConfig(cfg), config: cfg || null,
    };
  }

  KVC.repo = {
    resolveUrl: resolveUrl,
    parseRepoRef: parseRepoRef,
    fetchConfig: fetchConfig,
    primeConfig(owner, repo, config) { configCache.set(owner + "/" + repo, config); },
    describe: describe,
    quantFromConfig: quantFromConfig,
    capsFromConfig: capsFromConfig,
    quantFromRepoName: quantFromRepoName,
    normalizeQuant: normalizeQuant,
  };
})(globalThis);
