/* checkpoint.js — 从 ModelScope 直链读取 safetensors 头部,按模块汇总权重。
 *
 * 直接用 infer-memory-visualizer 的取数方式:
 *   resolve 直链(modelscope.cn/models/<owner>/<repo>/resolve/master/<file>)开放 CORS 且支持
 *   HTTP Range,因此在浏览器里可以只拉每个分片的 header(8 字节长度字段 + header JSON),
 *   不下载权重本体。index.json 提供分片清单与 张量→分片 映射(用于剔除同名旧副本)。
 *   owner 来自权重下拉(原始仓库 deepseek-ai/… 或 Eco-Tech/…)。
 *
 * 产出的行与引擎 weight_rows 同构:{ module, formula, full_bytes, shard, per_bytes },
 * 全模型 B 是 checkpoint 真实字节,每卡 B 按模块规则切分(专家 ÷EP、注意力/稠密/共享 ÷TP、
 * embedding/lm_head ÷TP（VocabParallelEmbedding）,norm/router 复制)。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});

  const REF = "master";
  const CONCURRENCY = 8;             // 分片起始并发
  const CONCURRENCY_MAX = 16;        // 自适应上限(HTTP/2 可承受更多)
  const CONCURRENCY_MIN = 4;         // 被限流(429/503/超时)时的下限
  const INITIAL_HEADER_BYTES = 64 * 1024;  // 首包 Range:8 B 长度 + header;超长再补拉
  const REQ_TIMEOUT_MS = 30000;      // 分片 header(小请求)
  const INDEX_TIMEOUT_MS = 180000;   // index.json 可达 30 MB+(Kimi-K2.5 34 MB),慢链路要放宽
  const RETRIES = 2;                 // 失败重试次数(索引/分片)

  const DTYPE_BYTES = {
    F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1,
    U8: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1, I4: 0.5, U4: 0.5,
    // 块级量化缩放(DeepSeek-V4.1 官方 checkpoint 大量使用):E8M0 是 1 B/元素的 scale,
    // 专家张量按 1/16 比例附带;漏掉会把整模型少算 ~4.6%(see 2026-11-10 对账)
    F8_E8M0: 1, F8_UE8M0: 1, F4_E2M1: 0.5, U16: 2, U32: 4,
  };

  const INDEX_CANDIDATES = [
    "model.safetensors.index.json",
    "quant_model_weights.safetensors.index.json",
    "pytorch_model.safetensors.index.json",
    "quant_model_weight_w8a8_dynamic.safetensors.index.json",
    "quant_model_weights.index.json",
  ];
  const SINGLE_CANDIDATES = [
    "model.safetensors", "quant_model_weights.safetensors",
    "quant_model_weight_w8a8.safetensors",
  ];
  const OPTIONAL_SHARDS = ["optional/quarot.safetensors", "quarot.safetensors"];

  // ---------- HTTP ----------
  let transport = null;

  function resolveUrl(owner, repo, file) {
    if (KVC.repo && KVC.repo.resolveUrl) return KVC.repo.resolveUrl(owner, repo, file);
    return `https://modelscope.cn/models/${owner}/${repo}/resolve/${REF}/${file}`;
  }

  async function req(url, headers, timeoutMs) {
    if (transport) return transport(url, headers || {}, timeoutMs || REQ_TIMEOUT_MS);
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs || REQ_TIMEOUT_MS);
    try {
      return await fetch(url, { headers: headers || {}, signal: ctl.signal });
    } finally { clearTimeout(timer); }
  }

  /** 带重试的请求:网络抖动/超时不再让整张表退回粗粒度分片。
   *  onThrottle:遇到 429/503/超时回调,用于调低分片并发。 */
  async function reqRetry(url, headers, timeoutMs, tries, onThrottle) {
    let lastErr = null;
    const n = tries === undefined ? RETRIES + 1 : tries;
    for (let i = 0; i < n; i++) {
      try {
        const res = await req(url, headers, timeoutMs);
        if (res.ok || res.status === 404) return res;
        if (res.status === 429 || res.status === 503) {
          if (onThrottle) onThrottle();
        }
        lastErr = new Error(`HTTP ${res.status}`);
      } catch (e) {
        if (onThrottle) onThrottle();
        lastErr = e;
      }
      if (i < n - 1) await new Promise((r) => setTimeout(r, 400 * (i + 1)));
    }
    throw lastErr || new Error("请求失败");
  }

  /** 分片并发控制器:连续成功时逐步升到上限,被限流时减半。 */
  function makeShardLimiter() {
    let limit = CONCURRENCY;
    let streak = 0;
    return {
      get limit() { return limit; },
      success() {
        if (limit >= CONCURRENCY_MAX) return;
        streak += 1;
        if (streak >= 8) { limit += 1; streak = 0; }
      },
      throttle() {
        limit = Math.max(CONCURRENCY_MIN, Math.floor(limit / 2));
        streak = 0;
      },
    };
  }

  /** 动态并发的 map:每完成一个任务按 limiter.limit 继续补位。 */
  async function mapWithConcurrencyDynamic(items, limiter, fn) {
    const out = new Array(items.length);
    let cursor = 0, active = 0;
    return new Promise((resolve, reject) => {
      function pump() {
        while (active < limiter.limit && cursor < items.length) {
          const i = cursor++;
          active += 1;
          Promise.resolve().then(() => fn(items[i], i)).then((res) => {
            active -= 1;
            out[i] = res;
            limiter.success();
            pump();
          }, (err) => {
            active -= 1;
            reject(err);
          });
        }
        if (active === 0 && cursor >= items.length) resolve(out);
      }
      pump();
    });
  }

  async function mapWithConcurrency(items, limit, fn) {
    const out = new Array(items.length);
    let cursor = 0;
    const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
      for (;;) {
        const i = cursor++;
        if (i >= items.length) return;
        out[i] = await fn(items[i], i);
      }
    });
    await Promise.all(workers);
    return out;
  }

  function readULong(buf) {
    const dv = new DataView(buf);
    if (typeof dv.getBigUint64 === "function") return Number(dv.getBigUint64(0, true));
    return dv.getUint32(0, true) + dv.getUint32(4, true) * 4294967296;
  }

  // ---------- 分片清单 ----------
  async function fetchManifest(owner, repo) {
    for (const file of INDEX_CANDIDATES) {
      let res;
      try { res = await reqRetry(resolveUrl(owner, repo, file), null, INDEX_TIMEOUT_MS); }
      catch (e) { continue; }
      if (!res.ok) continue;
      let idx;
      try { idx = await res.json(); } catch (e) { continue; }
      const wm = idx && idx.weight_map;
      if (!wm || typeof wm !== "object") continue;
      const shards = Array.from(new Set(Object.values(wm)))
        .filter((s) => typeof s === "string" && s.endsWith(".safetensors")).sort();
      if (shards.length) return { shards: shards, weightMap: wm };
    }
    for (const file of SINGLE_CANDIDATES) {
      try {
        const res = await reqRetry(resolveUrl(owner, repo, file), { Range: "bytes=0-7" });
        if (res.ok) return { shards: [file], weightMap: null };
      } catch (e) { /* 不存在 */ }
    }
    throw new Error("未找到 safetensors 权重清单");
  }

  async function fetchOptionalShards(owner, repo) {
    const found = [];
    await mapWithConcurrency(OPTIONAL_SHARDS, OPTIONAL_SHARDS.length, async (file) => {
      try {
        const res = await reqRetry(resolveUrl(owner, repo, file), { Range: "bytes=0-7" }, REQ_TIMEOUT_MS, 1);
        if (res.ok) found.push(file);
      } catch (e) { /* 不存在 */ }
    });
    return found;
  }

  // ---------- header 解析 ----------
  async function fetchShardTensors(owner, repo, file, onThrottle) {
    const url = resolveUrl(owner, repo, file);
    // 一次 Range 预取 64 KiB:前 8 B 是 header 长度,其余是 header JSON。
    // 绝大多数分片的 header < 64 KiB,可省掉第二次 Range;超长时才补拉剩余部分。
    let res = await reqRetry(url, { Range: `bytes=0-${INITIAL_HEADER_BYTES - 1}` },
      REQ_TIMEOUT_MS, RETRIES + 1, onThrottle);
    if (!res.ok) throw new Error(`header 长度读取失败: HTTP ${res.status}`);
    const first = await res.arrayBuffer();
    if (first.byteLength < 8) throw new Error("safetensors header 长度字段不足 8 字节");
    const len = readULong(first);
    if (!(len > 0 && len < 64 * 1024 * 1024)) throw new Error(`safetensors header 长度异常: ${len}`);
    const total = 8 + len;
    let header;
    if (first.byteLength >= total) {
      header = new Uint8Array(first, 8, len);
    } else {
      // header 超过首包(64 KiB):从首包末尾继续补拉
      const restRes = await reqRetry(url, { Range: `bytes=${first.byteLength}-${total - 1}` },
        REQ_TIMEOUT_MS, RETRIES + 1, onThrottle);
      if (!restRes.ok) throw new Error(`header 读取失败: HTTP ${restRes.status}`);
      const rest = new Uint8Array(await restRes.arrayBuffer());
      const copied = first.byteLength - 8;
      if (copied + rest.length < len) throw new Error("safetensors header 被截断");
      header = new Uint8Array(len);
      header.set(new Uint8Array(first, 8, copied), 0);
      header.set(rest.subarray(0, len - copied), copied);
    }
    const json = JSON.parse(new TextDecoder().decode(header));
    const out = [];
    for (const name of Object.keys(json)) {
      if (name === "__metadata__") continue;
      const info = json[name];
      if (!info || !Array.isArray(info.shape)) continue;
      const numel = info.shape.reduce((a, b) => a * b, 1);
      const bytes = numel * (DTYPE_BYTES[String(info.dtype || "").toUpperCase()] || 0);
      out.push({ name: name, dtype: String(info.dtype || ""), shape: info.shape.slice(), bytes: bytes });
    }
    return out;
  }

  const progressSubs = new Map();

  function emitProgress(owner, repo, p) {
    const fn = progressSubs.get(repoKey(owner, repo));
    if (fn) fn(p);
  }

  async function fetchTensors(owner, repo, onProgress) {
    // index.json 与 optional 权重探测互不依赖,并行发出省 RTT
    const [manifest, optional] = await Promise.all([
      fetchManifest(owner, repo),
      fetchOptionalShards(owner, repo),
    ]);
    const shards = manifest.shards.concat(optional.filter((f) => manifest.shards.indexOf(f) < 0));
    let done = 0;
    emitProgress(owner, repo, { done: 0, total: shards.length });
    const limiter = makeShardLimiter();
    const lists = await mapWithConcurrencyDynamic(shards, limiter, async (shard) => {
      const tensors = await fetchShardTensors(owner, repo, shard, () => limiter.throttle());
      done += 1;
      emitProgress(owner, repo, { done: done, total: shards.length });
      if (manifest.weightMap && manifest.shards.indexOf(shard) >= 0) {
        return tensors.filter((t) => manifest.weightMap[t.name] === shard);
      }
      return tensors;
    });
    return { tensors: lists.reduce((a, b) => a.concat(b), []), shards: shards.length };
  }

  // ---------- 模块归类(沿用 visualizer 的规则) ----------
  const ENGRAM = ["engram", "ple."];
  const VISION = ["vision", "visual", "projector", "patch_merge", "vae", "vision_model"];
  const EMBEDDING = ["embed_tokens", "word_embedding", "wte."];
  const LM_HEAD = ["lm_head", "final_fc", "score_head"];
  const SHARED_EXPERT = ["shared_expert", "share_expert", "shared_mlp"];
  const ROUTER = ["router", "expert_bias", "e_score", "tid2eid", ".gate.weight", ".gate.bias"];
  const NORM = ["layernorm", "rmsnorm", "norm.weight", "norm.", "norm1", "norm2", "q_norm",
    "k_norm", "kv_norm", "ln_1", "ln_2", "final_norm"];
  const ATTENTION = ["attention", "attn", "q_proj", "k_proj", "v_proj", "o_proj", "wq", "wkv",
    "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "index", "linear_attn",
    "mamba", "a_log", "conv1d", "dt_bias", "mixer"];
  const DENSE_MLP = ["gate_proj", "up_proj", "down_proj", "dense_h_to_4h", "dense_4h_to_h",
    "fc1", "fc2", "linear_fc1", "linear_fc2", "mlp", "ffn"];
  const OPROJ = ["o_proj", "out_proj", "wo_a", "wo_b"];

  function includes(name, words) {
    const n = name.toLowerCase();
    return words.some((w) => n.indexOf(w) >= 0);
  }

  function classifyTensor(name) {
    // Engram(n-gram 条件记忆表):
    //   - CPU offload 的超大 embedding 表(ple.* / engram.*embed* / engram.*table* / *_codes / *_scales)计入 host 内存,per_bytes=0
    //   - NPU 常驻的投影/门控参数(engram.wkv / q_weight / k_weight / short_conv / norm)留在显存(replicated)
    if (/(^|\.)ple\./i.test(name)
      || (includes(name, ENGRAM) && /(^|\.)(engram\.embed|engram_emb|engram\.table)|embeddings?|table|_codes|_scales/i.test(name))) {
      return "engram";
    }
    if (includes(name, ENGRAM) || /(^|\.)engram\./i.test(name)) {
      return "engram_npu";
    }
    if (includes(name, VISION)) return "vision";
    if (includes(name, EMBEDDING) || /(^|\.)(embed|tok_emb)\./i.test(name)) return "embedding";
    if (includes(name, LM_HEAD) || /(^|\.)head\./i.test(name)
      || /(^|\.)shared_head\.(head|output)\./i.test(name)) return "lm_head";
    if (includes(name, ["shared_expert_gate"])) return "router";
    if (includes(name, SHARED_EXPERT)) return "shared_expert";
    if (/(^|\.)routed_expert_(down|up)_proj\./i.test(name)) return "dense_mlp";
    if (/(^|\.)routed_expert_norm\./i.test(name)) return "norm";
    if (/(^|\.)experts?\./i.test(name)) return "routed_expert";
    if (includes(name, ROUTER)) return "router";
    if (name.toLowerCase().indexOf("expert") >= 0) return "routed_expert";
    if (includes(name, NORM)) return "norm";
    if (/(^|[._])moe(?=[._]|$)/i.test(name)) return "routed_expert";
    if (includes(name, ATTENTION)) return "attention";
    if (includes(name, DENSE_MLP)) return "dense_mlp";
    return "other";
  }

  const CATEGORY_ORDER = {
    attention: 0, shared_expert: 1, routed_expert: 2, dense_mlp: 3, router: 4,
    norm: 5, embedding: 6, lm_head: 7, engram_npu: 8, engram: 9, vision: 10, other: 11,
  };

  /** MTP/draft 张量:独立 mtp 命名、shared_head/eh_proj/markov_w[12]/confidence_head、或主干层号 ≥ 主干层数(排除视觉编码器层)。 */
  function isMtpTensor(name, mainLayers) {
    if (/(^|\.)(mtp|mtp_layers|nextn_predict_layers)(\.|_)/i.test(name)) return true;
    if (/(^|\.)shared_head(\.|$)/i.test(name)) return true;
    if (/(^|\.)(eh_proj|e_proj|h_proj|enorm|hnorm|markov_w[12]|confidence_head|main_proj)(\.|$)/i.test(name)) return true;
    if (/(?:^|\.)(?:vision|visual|vision_model|vision_tower)\./i.test(name)) return false;
    const m = name.match(/(?:^|\.)layers\.(\d+)(?:\.|$)/);
    return Boolean(m && mainLayers > 0 && Number(m[1]) >= mainLayers);
  }

  /* attention 子模块的并行类 → 每 rank 的除数。
   *   "replicated"  — ReplicatedLinear / nn.Linear：每 rank 复制全量 → 除数 1
   *   "tp"          — Column/RowParallelLinear：按 TP 切分       → 除数 tp
   *   "dsa_cp_gated"— DSA CP 开 = ReplicatedLinear(1)，关 = ColumnParallel(tp)
   *
   * 源码(V3/V3.2/V4/V4.1/GLM-5):
   *   deepseek_v2.py:493/517: q_a_proj, kv_a_proj_with_mqa = ReplicatedLinear
   *   deepseek_v4/model.py & deepseek_v41/model.py: wq_a/wkv=replicated, wq_b=dsa_cp_gated, wo_a/wo_b=tp
   *   indexer.py / compressor.py: wq_b, weights_proj, wk, k_norm, wkv, wgate = replicated */
  const ATTENTION_SUBMODULE = {
    deepseek_v2: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
    },
    deepseek_v3: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
      wq_a: "replicated",
      wkv: "replicated",
    },
    deepseek_v32: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
      wq_a: "replicated",
      wkv: "replicated",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
    },
    deepseek_v4: {
      wq_a: "replicated", wkv: "replicated", wq_b: "dsa_cp_gated",
      wo_a: "tp", wo_b: "tp",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
      "compressor.wkv": "replicated",
      "compressor.wgate": "replicated",
    },
    deepseek_v41: {
      wq_a: "replicated", wkv: "replicated", wq_b: "dsa_cp_gated",
      wo_a: "tp", wo_b: "tp",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
      "compressor.wkv": "replicated",
      "compressor.wgate": "replicated",
    },
    glm_moe_dsa: {
      q_a_proj: "replicated",
      wq_b: "replicated",
      kv_a_proj_with_mqa: "replicated",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
    },
    hy_v4: {
      q_a_proj: "replicated",
      wq_b: "replicated",
      kv_a_proj_with_mqa: "replicated",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
    },
    kimi_k2: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
    },
    kimi_linear: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
    },
    bailing_hybrid: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
    },
    minimax_m3_vl: {
      indexer_proj: "tp",
    },
  };

  // 正交注意力特征回退表（未在 ATTENTION_SUBMODULE 显式登记 model_type 且传入 c.attnSharding 时生效）
  const ATTN_SHARDING_TRAITS = {
    mla: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
      wq_a: "replicated",
      wkv: "replicated",
    },
    dsa_mla: {
      q_a_proj: "replicated",
      kv_a_proj_with_mqa: "replicated",
      wq_a: "replicated",
      wkv: "replicated",
      "indexer.wq_b": "replicated",
      "indexer.weights_proj": "replicated",
      "indexer.wk": "replicated",
      "indexer.k_norm": "replicated",
    },
  };

  /** 张量名 → attention 子模块键；支持 HF `.self_attn.` 与量化仓库 `.attn.`。 */
  function attentionSubmodule(name) {
    const n = String(name).toLowerCase();
    const m = n.match(/(?:^|\.)(?:self_attn|attn)\.(.+)$/);
    if (!m) return null;
    const parts = m[1].split(".");
    if ((parts[0] === "indexer" || parts[0] === "compressor") && parts.length > 1) {
      return parts[0] + "." + parts[1];
    }
    return parts[0];
  }

  /** 分片「语义类别」——决定标签文字，与除数分开：
   *    "replicated" — 复制到每个 rank，与 TP/EP 无关 → 标签「全量」
   *    "tp"         — 按 TP 切分（TP=1 时数值不变，但语义仍是 ÷TP1）
   *    "ep"         — 按 EP 切分 */
  function shardKindFor(category, mod, isMoe, tp, ep, ctx) {
    const c = ctx || {};
    const tName = String(c.tensorName || "");
    // DSpark / MTP 中的 ReplicatedLinear / Embedding / confidence head / norm 固定全量复制
    if (/(^|\.)(markov_w[12]|confidence_head|e_proj|h_proj|eh_proj|enorm|hnorm)(\.|$)/i.test(tName)) {
      return "replicated";
    }
    switch (mod) {
      case "routed_expert": return "ep";
      case "attention": {
        const mt = String(c.modelType || "").toLowerCase();
        const table = Object.prototype.hasOwnProperty.call(ATTENTION_SUBMODULE, mt)
          ? ATTENTION_SUBMODULE[mt]
          : (c.attnSharding && Object.prototype.hasOwnProperty.call(ATTN_SHARDING_TRAITS, c.attnSharding)
            ? ATTN_SHARDING_TRAITS[c.attnSharding] : null);
        const sub = attentionSubmodule(tName);
        const cls = (table && sub && Object.prototype.hasOwnProperty.call(table, sub))
          ? table[sub] : "tp";
        if (cls === "replicated") return "replicated";
        if (cls === "dsa_cp_gated") return c.dsaCp ? "replicated" : "tp";
        return "tp";
      }
      case "shared_expert":
        return c.useSequenceParallelMoe ? "replicated" : "tp";
      case "embedding":
      case "lm_head":
      case "dense_mlp":
      case "vision":
        return "tp";
      case "engram_npu":
      case "engram":
      case "router":
      case "norm":
      default:
        return "replicated";
    }
  }

  /** 语义类别 → 每 rank 除数。 */
  function divisorForKind(kind, tp, ep) {
    if (kind === "replicated") return 1;
    if (kind === "ep") return Math.max(1, ep);
    return Math.max(1, tp);
  }

  function divisorFor(category, mod, isMoe, tp, ep, ctx) {
    return divisorForKind(shardKindFor(category, mod, isMoe, tp, ep, ctx), tp, ep);
  }

  function shortName(name) {
    return name
      .replace(/^(model|transformer|language_model)\./, "")
      .replace(/^layers\.\*\./, "")
      .replace(/^model\.layers\.\*\./, "");
  }

  /** 参数张量后缀:量化辅助张量(scale/bias/deq_scale…)并入所属模块。 */
  const PARAM_SUFFIX = /\.(weight|bias|weight_scale|weight_offset|weight_scale_inv|scale|offset|scales|zeros|qweight|qzeros|g_idx|deq_scale|quant_bias|input_scale|input_offset)$/;

  /** DSpark 专属张量名(main_proj / markov head / dspark.*)。 */
  const DSPARK_NAME = /(^|\.)(markov_w[12]|main_proj|dspark)(\.|$)/i;

  /** 张量清单里是否真的带 MTP / DSpark 权重(spec 方式选项的依据)。 */
  function capabilitiesFromTensors(tensors, mainLayers) {
    let mtp = false, dspark = false;
    for (const t of tensors || []) {
      if (!mtp && isMtpTensor(t.name, mainLayers)) mtp = true;
      if (!dspark && DSPARK_NAME.test(t.name)) dspark = true;
      if (mtp && dspark) break;
    }
    return { mtp: mtp, dspark: dspark };
  }

  /** 存储 dtype → 计算式里的字节函数名(bf16_bytes / int8_bytes / fp8_bytes …)。 */
  function dtypeFn(dtype) {
    const d = String(dtype || "").toUpperCase();
    if (d === "BF16") return "bf16";
    if (d === "F16") return "fp16";
    if (d === "F32") return "fp32";
    if (d === "F64") return "fp64";
    if (d === "I8" || d === "U8") return "int8";
    if (d === "I4" || d === "U4") return "int4";
    if (d === "F8_E4M3" || d === "F8_E5M2") return "fp8";
    return d.toLowerCase();
  }

  /**
   * 张量清单 → 逐模块行。
   * opts: { tp, ep, isMoe, mainLayers, enableMtp }
   */
  function rowsFromTensors(tensors, opts) {
    const tp = Math.max(1, Math.trunc(opts.tp || 1));
    const ep = Math.max(1, Math.trunc(opts.ep || tp));
    const isMoe = Boolean(opts.isMoe);
    const mainLayers = Math.trunc(opts.mainLayers || 0);
    const enableMtp = Boolean(opts.enableMtp);
    // attention 分片规则需要的上下文：模型族 + DSA CP 开关 + SP MoE
    const modelType = String(opts.modelType || "");
    const dsaCp = Boolean(opts.dsaCp);
    const useSequenceParallelMoe = Boolean(opts.useSequenceParallelMoe);
    const attnSharding = opts.attnSharding ? String(opts.attnSharding) : "";
    const groups = new Map();
    let totalFull = 0;
    for (const t of tensors) {
      if (!(t.bytes > 0)) continue;
      const mtp = isMtpTensor(t.name, mainLayers);
      if (mtp && !enableMtp) continue;
      const mod = classifyTensor(t.name);
      const category = mtp ? "MTP" : mod;
      const shardKind = shardKindFor(category, mod, isMoe, tp, ep,
        {
          tensorName: t.name, modelType: modelType, dsaCp: dsaCp,
          useSequenceParallelMoe: useSequenceParallelMoe,
          attnSharding: attnSharding,
        });
      const divisor = divisorForKind(shardKind, tp, ep);
      const display = shortName(t.name.replace(/\.\d+(?=\.|$)/g, ".*")).replace(PARAM_SUFFIX, "");
      const key = [category, display, divisor].join("|");
      let g = groups.get(key);
      if (!g) {
        g = {
          module: display, category: category, mod: mod, divisor: divisor,
          shardKind: shardKind,
          count: 0, full_bytes: 0, per_bytes: 0, sigs: new Map(),
          layers: new Set(), experts: new Set(),
        };
        groups.set(key, g);
      }
      const numel = t.shape.reduce((a, b) => a * b, 1);
      const bpe = numel ? t.bytes / numel : 0;
      const lm = t.name.match(/(?:^|\.)layers\.(\d+)(?:\.|$)/);
      if (lm) g.layers.add(Number(lm[1]));
      const em = t.name.match(/\.experts?\.(\d+)(?:\.|$)/);
      if (em) g.experts.add(Number(em[1]));
      const suffix = (t.name.match(PARAM_SUFFIX) || [""])[0];
      const sigKey = `${t.dtype}|${t.shape.join("x")}|${suffix}`;
      let sig = g.sigs.get(sigKey);
      if (!sig) {
        sig = { dtype: t.dtype, shape: t.shape.slice(), bpe: bpe, count: 0, bytes: 0,
          suffix: suffix, layers: new Set(), experts: new Set() };
        g.sigs.set(sigKey, sig);
      }
      if (lm) sig.layers.add(Number(lm[1]));
      if (em) sig.experts.add(Number(em[1]));
      sig.count += 1;
      sig.bytes += t.bytes;
      g.count += 1;
      g.full_bytes += t.bytes;
      g.per_bytes += t.bytes / divisor;
      totalFull += t.bytes;
    }
    // 每个 signature(权重 / weight_scale / weight_offset / scale …)各占一行:
    // 量化辅助张量也单独计算,模块名后缀区分。
    const rows = [];
    for (const g of groups.values()) {
      const sigs = Array.from(g.sigs.values()).sort((a, b) => b.bytes - a.bytes);
      for (const sig of sigs) {
        const isMtp = g.category === "MTP";
        const nL = sig.layers.size, nE = sig.experts.size;
        const layerName = isMtp ? "draft_layers"
          : (mainLayers > 0 && nL === mainLayers ? "num_hidden_layers" : "layers");
        const parts = [];
        if (sig.count > 1) {
          if (nL > 0 && nE > 1 && sig.count === nL * nE) {
            parts.push(`${layerName}(${nL})`, `n_routed_experts(${nE})`);
          } else if (nL > 0 && sig.count === nL) {
            parts.push(`${layerName}(${nL})`);
          } else if (nE > 1 && sig.count === nE) {
            parts.push(`n_routed_experts(${nE})`);
          } else {
            parts.push(String(sig.count));
          }
        }
        const shape = sig.shape.length ? sig.shape.join(" × ") : "1";
        const formula = `${dtypeFn(sig.dtype)}_bytes(${shape})`
          + (parts.length ? " × " + parts.join(" × ") : "");
        const suffix = sig.suffix && sig.suffix !== ".weight" ? sig.suffix : "";
        const row = {
          module: g.module + suffix, category: g.category, mod: g.mod,
          formula: formula, full_bytes: Math.round(sig.bytes), count: sig.count,
        };
        if (g.mod === "engram") {
          row.shard = "host（CPU offload）";
          row.host = true;
          row.per_bytes = 0;
        } else {
          // 标签按「语义类别」决定，不能由除数反推：
          //   TP=1 时 divisor === 1 与「复制」同值，但语义不同（÷TP1 vs 不切分）。
          let shard;
          if (g.shardKind === "replicated") shard = "全量";
          else if (g.shardKind === "ep") shard = ep > 1 ? "÷EP" + ep : "全量";
          else shard = "÷TP" + tp;
          row.shard = shard;
          row.per_bytes = Math.round(sig.bytes / g.divisor);
        }
        rows.push(row);
      }
    }
    rows.sort((a, b) => {
      const am = a.category === "MTP", bm = b.category === "MTP";
      if (am !== bm) return am ? 1 : -1;
      const ca = CATEGORY_ORDER[a.category] !== undefined ? CATEGORY_ORDER[a.category] : 11;
      const cb = CATEGORY_ORDER[b.category] !== undefined ? CATEGORY_ORDER[b.category] : 11;
      if (ca !== cb) return ca - cb;
      if (a.full_bytes !== b.full_bytes) return b.full_bytes - a.full_bytes;
      return a.module < b.module ? -1 : (a.module > b.module ? 1 : 0);
    });
    for (const r of rows) if (r.category === "MTP") r.module = "MTP·" + r.module;
    return { rows: rows, totalFullBytes: totalFull };
  }

  // ---------- 缓存 ----------
  const resultCache = new Map();   // repo → Promise<{tensors, shards}>
  const pending = new Map();

  function getCached(owner, repo) { return resultCache.get(repoKey(owner, repo)) || null; }

  function repoKey(owner, repo) { return `${owner}/${repo}`; }

  function fetchRepo(owner, repo, onProgress) {
    const key = repoKey(owner, repo);
    // 复用 pending promise 时也要更新订阅者,否则首次加载后重新渲染会丢掉进度
    if (onProgress) progressSubs.set(key, onProgress);
    if (resultCache.has(key)) return Promise.resolve(resultCache.get(key));
    if (pending.has(key)) return pending.get(key);
    const p = fetchTensors(owner, repo, onProgress).then((res) => {
      resultCache.set(key, res);
      pending.delete(key);
      return res;
    }, (err) => {
      pending.delete(key);
      throw err;
    });
    pending.set(key, p);
    return p;
  }

  /** 模块行(带缓存);失败时抛错,由调用方保留引擎分片表。 */
  async function moduleRowsFor(owner, repo, opts, onProgress) {
    const res = await fetchRepo(owner, repo, onProgress);
    const out = rowsFromTensors(res.tensors, opts);
    out.caps = capabilitiesFromTensors(res.tensors, Math.trunc(opts.mainLayers || 0));
    return out;
  }

  /** 已拉取过的仓库同步出模块行(用于参数变化时避免表格闪烁)。 */
  function rowsFromCache(owner, repo, opts) {
    const res = resultCache.get(repoKey(owner, repo));
    if (!res) return null;
    const out = rowsFromTensors(res.tensors, opts);
    out.caps = capabilitiesFromTensors(res.tensors, Math.trunc(opts.mainLayers || 0));
    return out;
  }

  KVC.checkpoint = {
    primeCache(owner, repo, snapshot) {
      if (snapshot && Array.isArray(snapshot.tensors)) resultCache.set(repoKey(owner, repo), snapshot);
    },
    moduleRowsFor: moduleRowsFor,
    // dtype → 字节数(CHECKPOINT 的 E8M0/F4 表;测试与外部核对用)
    dtypeBytes: (d) => DTYPE_BYTES[String(d || "").toUpperCase()] || 0,
    rowsFromTensors: rowsFromTensors,
    rowsFromCache: rowsFromCache,
    capabilitiesFromTensors: capabilitiesFromTensors,
    classifyTensor: classifyTensor,
    isMtpTensor: isMtpTensor,
    getCached: getCached,
    resolveUrl: resolveUrl,
    setTransport: fn => { transport = typeof fn === "function" ? fn : null; },
  };
})(globalThis);
