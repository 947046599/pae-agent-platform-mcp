// parser.js — 浏览器端输入解析：aisbench Plotly HTML + vllm/vllm-ascend 服务化日志
(function (root, factory) {
  if (typeof module !== 'undefined' && module.exports) module.exports = factory();
  else root.VPP = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ---------- aisbench Plotly HTML ----------
  // 格式：Plotly.newPlot(div, [data], layout, config)；data 中：
  //  - 请求时间线 trace：hovertext 数组，每个非空项 "TTFT(s): a→b=c ... Decode(s): d→e=f ... E2E(s): g→h=i"
  //  - 并发 trace：hovertext 含 "Concurrency"，x/y 为二进制 {"dtype":"f4"/"f8","bdata":"<base64>"}
  function extractArgs(s, start) {
    let args = [], depth = 1, cur = '', inStr = false, esc = false;
    for (let i = start; i < s.length; i++) {
      const c = s[i];
      if (inStr) {
        cur += c;
        if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false;
        continue;
      }
      if (c === '"') { inStr = true; cur += c; continue; }
      if ('[{('.includes(c)) { depth++; cur += c; continue; }
      if (']})'.includes(c)) {
        depth--;
        if (depth === 0) { if (cur.trim()) args.push(cur.trim()); return args; }
        cur += c; continue;
      }
      if (c === ',' && depth === 1) { args.push(cur.trim()); cur = ''; continue; }
      cur += c;
    }
    return args;
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }
  function decodeArr(v) {
    if (Array.isArray(v)) return v;
    if (v && typeof v === 'object' && v.bdata) {
      const bytes = b64ToBytes(v.bdata);
      if (v.dtype === 'f4') return new Float32Array(bytes.buffer, 0, bytes.length / 4);
      if (v.dtype === 'f8') return new Float64Array(bytes.buffer, 0, bytes.length / 8);
    }
    return null;
  }

  const REQ_RE = /TTFT\(s\): ([\d.]+)→([\d.]+)=([\d.]+).*?Decode\(s\): ([\d.]+)→([\d.]+)=([\d.]+).*?E2E\(s\): ([\d.]+)→([\d.]+)=([\d.]+)/s;

  // 返回 {requests: [[arrival, ttft, decodeDur]...], conc: [[t,c]...], raw: {...}}
  function parseAisbenchHtml(text) {
    const idx = text.indexOf('Plotly.newPlot(');
    if (idx < 0) throw new Error('未找到 Plotly.newPlot —— 不是 aisbench 请求分布图格式');
    const args = extractArgs(text, idx + 'Plotly.newPlot('.length);
    let data;
    try { data = JSON.parse(args[1]); } catch (e) { throw new Error('Plotly 数据解析失败: ' + e.message); }
    const requests = [], conc = [];
    let reqCount = 0;
    for (const t of (data || [])) {
      if (!Array.isArray(t.hovertext)) continue;
      const sample = String(t.hovertext.find(h => h) || '');
      if (sample.includes('TTFT(s)')) {
        for (const h of t.hovertext) {
          if (!h) continue;
          const m = String(h).match(REQ_RE);
          if (m) { requests.push([+m[1], +m[3], +m[6]]); reqCount++; } // [arrival, ttft, decodeDur]
        }
      } else if (sample.includes('Concurrency')) {
        const cx = decodeArr(t.x), cy = decodeArr(t.y);
        if (cx && cy) for (let i = 0; i < cx.length; i++) if (cx[i] != null) conc.push([+cx[i], +cy[i]]);
      }
    }
    if (!reqCount) throw new Error('未从 hovertext 提取到请求数据（格式可能已变化）');
    requests.sort((a, b) => a[0] - b[0]);
    return { requests: requests, conc: conc, nParsed: reqCount };
  }

  // ---------- vllm / vllm-ascend 服务化日志 ----------
  // 返回 {found: {mnbt, mns, mml, kvTokens, gpuMemUtil, model, longTh, chunked, maxConc,
  //               blockSize, prefixCaching, maxPP, tp, pp, nnodes, quantization},
  //        stats: {maxRunning, maxWaiting, engine 00020003 等统计}}
  //
  // 两种日志形态：
  //  1) 逐行 key=value（config.py 打印）：max_num_batched_tokens=16384
  //  2) `non-default args: {...}`（arg_utils 打印的 Python repr dict）：
  //     non-default args: {'model_tag': '...', 'max_model_len': 202752, 'block_size': 128,
  //       'max_num_batched_tokens': 4096, 'max_num_seqs': 128, 'enable_prefix_caching': True,
  //       'kv_transfer_config': KVTransferConfig(kv_connector='MultiConnector', ...), ...}
  //     值含 True/False/None、嵌套 dict/list、对象构造 KVTransferConfig(...) —— 需配对括号感知扫描。
  // 两种来源都解析时，non-default args 为权威（它就是实际生效的非默认参数），覆盖逐行结果。

  // 扫描 Python repr dict 的顶层键值（s[pos] 必须是 '{'）。
  // 嵌套 dict / list / 对象构造 / 字符串整体作为原始串跳过，返回 {map, end}
  function scanPyDict(s, pos) {
    const map = {};
    const n = s.length;
    // 从 start 起扫描一个值的结束位置（顶层逗号或 dict 闭合 '}' 处，不含该字符）
    const valueEnd = start => {
      let depth = 0, inStr = false, q = '';
      for (let j = start; j < n; j++) {
        const c = s[j];
        if (inStr) {
          if (c === '\\') { j++; continue; }
          if (c === q) inStr = false;
          continue;
        }
        if (c === "'" || c === '"') { inStr = true; q = c; continue; }
        if ('[{('.includes(c)) { depth++; continue; }
        if (']})'.includes(c)) {
          if (depth === 0) return j;      // dict 顶层闭合
          depth--; continue;
        }
        if (c === ',' && depth === 0) return j;   // 顶层逗号 = 值结束
      }
      return n;
    };
    let i = pos + 1;                       // 跳过 '{'
    while (i < n) {
      while (i < n && /[\s,]/.test(s[i])) i++;   // 跳过空白与残余逗号
      if (i >= n || s[i] === '}') break;
      // 键：'key' / "key"
      if (s[i] !== "'" && s[i] !== '"') break;
      const q = s[i];
      let key = '', j = i + 1;
      for (; j < n; j++) {
        if (s[j] === '\\') { key += s[j + 1] || ''; j++; continue; }
        if (s[j] === q) break;
        key += s[j];
      }
      i = j + 1;
      while (i < n && s[i] === ' ') i++;
      if (s[i] !== ':') break;             // 非预期结构 → 放弃剩余
      i++;
      while (i < n && s[i] === ' ') i++;
      const end = valueEnd(i);
      map[key] = s.slice(i, end).trim();
      i = end;
    }
    return map;
  }

  // repr 值 → JS 值（嵌套结构保持原始串）
  function pyVal(raw) {
    if (raw === 'True') return true;
    if (raw === 'False') return false;
    if (raw === 'None') return null;
    if (/^-?\d+$/.test(raw)) return parseInt(raw, 10);
    if (/^-?[\d.]+(?:[eE][+-]?\d+)?$/.test(raw) && /\d\.\d/.test(raw)) return parseFloat(raw);
    if (/^'[^']*'$/.test(raw) || /^"[^"]*"$/.test(raw)) return raw.slice(1, -1);
    return raw;   // 嵌套 dict / list / KVTransferConfig(...) 等 → 原始串
  }

  function extractIntField(s, keys) {
    if (s == null) return undefined;
    const str = String(s);
    for (let i = 0; i < keys.length; i++) {
      const re = new RegExp("['\"]?" + keys[i] + "['\"]?\\s*[:=]\\s*(\\d+)");
      const m = str.match(re);
      if (m) return +m[1];
    }
    return undefined;
  }

  function parseParallelBlock(raw) {
    const out = {};
    const dp = extractIntField(raw, ['data_parallel_size', 'dp_size']);
    const tp = extractIntField(raw, ['tensor_parallel_size', 'tp_size']);
    const pp = extractIntField(raw, ['pipeline_parallel_size', 'pp_size']);
    const ep = extractIntField(raw, ['expert_parallel_size', 'ep_size']);
    if (dp != null) out.dp = dp;
    if (tp != null) out.tp = tp;
    if (pp != null) out.pp = pp;
    if (ep != null) out.ep = ep;
    return out;
  }

  function extractNamedDict(s, name) {
    if (!s) return null;
    const re = new RegExp("['\"]" + name + "['\"]\\s*:\\s*\\{");
    const m = re.exec(s);
    if (!m) return null;
    const brace = s.indexOf('{', m.index + name.length);
    if (brace < 0) return null;
    let depth = 0, inStr = false, q = '';
    for (let i = brace; i < s.length; i++) {
      const c = s[i];
      if (inStr) {
        if (c === '\\') { i++; continue; }
        if (c === q) inStr = false;
        continue;
      }
      if (c === "'" || c === '"') { inStr = true; q = c; continue; }
      if (c === '{') depth++;
      else if (c === '}') {
        depth--;
        if (depth === 0) return s.slice(brace, i + 1);
      }
    }
    return null;
  }

  function mergePar(dst, src) {
    if (!src) return dst;
    if (src.dp != null) dst.dp = src.dp;
    if (src.tp != null) dst.tp = src.tp;
    if (src.pp != null) dst.pp = src.pp;
    if (src.ep != null) dst.ep = src.ep;
    return dst;
  }

  function parseServiceLog(text) {
    const found = {};
    const num = (m, g) => (m ? parseInt(m[g].replace(/,/g, ''), 10) : undefined);

    const lines = text.split(/\r?\n/);
    let maxRunning = 0, maxWaiting = 0;
    for (const line of lines) {
      let m;
      if (found.mnbt == null && (m = line.match(/max_num_batched_tokens[=: ]+(\d+)/))) found.mnbt = +m[1];
      if (found.mns == null && (m = line.match(/max_num_seqs[=: ]+(\d+)/))) found.mns = +m[1];
      if (found.mml == null && (m = line.match(/max_model_len[=: ]+(\d+)/))) found.mml = +m[1];
      if (found.dp == null && (m = line.match(/data_parallel_size[=: ]+(\d+)/))) found.dp = +m[1];
      if (found.tp == null && (m = line.match(/tensor_parallel_size[=: ]+(\d+)/))) found.tp = +m[1];
      if (found.pp == null && (m = line.match(/pipeline_parallel_size[=: ]+(\d+)/))) found.pp = +m[1];
      if (found.ep == null && (m = line.match(/expert_parallel_size[=: ]+(\d+)/))) found.ep = +m[1];
      if (found.enableEP == null && (m = line.match(/enable_expert_parallel[=: ]+(True|False)/))) found.enableEP = m[1] === 'True';
      if (found.longTh == null && (m = line.match(/long_prefill_token_threshold[=: ]+(\d+)/))) found.longTh = +m[1];
      if (found.chunked == null && (m = line.match(/chunked_prefill_enabled[=: ]+(True|False)/))) found.chunked = m[1] === 'True';
      if (found.gpuMemUtil == null && (m = line.match(/gpu_memory_utilization[=: ]+([\d.]+)/))) found.gpuMemUtil = +m[1];
      // 兼容两种形态:老版 "# GPU KV cache size: X tokens" / 新版无 # 前缀;数字可带千分位逗号
      if (found.kvTokens == null && (m = line.match(/#?\s*(?:GPU|NPU)\s*KV cache size[=: ]+([\d,]+)\s*tokens?/i))) found.kvTokens = num(m, 1);
      if (found.maxConc == null && (m = line.match(/Maximum concurrency for [\d,]+ tokens per request[=: ]+([\d.]+)x/))) found.maxConc = +m[1];
      if (found.blockSize == null && (m = line.match(/Setting block size to (\d+)/))) found.blockSize = +m[1];
      if (found.model == null && (m = line.match(/\bmodel[=:]\s*['\"]([^'\"]+)['\"]/))) found.model = m[1];
      // kv-calculator 预填与对拍锚点:MTP spec / async 调度 / 可用 KV / 逐 rank 权重 / world_size
      if (found.specTokens == null && (m = line.match(/num_spec(?:ulative)?_tokens[=: ']+(\d+)/))) found.specTokens = +m[1];
      if (found.asyncSched == null && /Asynchronous scheduling is enabled/.test(line)) found.asyncSched = true;
      if (found.kvAvailGiB == null && (m = line.match(/Available KV cache memory:\s*([\d.]+)\s*GiB/))) found.kvAvailGiB = +m[1];
      if ((m = line.match(/Loading model weights took\s*([\d.]+)\s*GB/))) {
        if (!found.weightsGb) found.weightsGb = [];
        found.weightsGb.push(+m[1]);   // PP×TP 每 worker 一行(kv-calculator 逐 stage 对拍锚点)
      }
      if (found.worldSize == null && (m = line.match(/\bworld_size[=: ]+(\d+)/))) found.worldSize = +m[1];
      // 显存容量锚点:NPU HBM 总量(设备推断依据);权重/non-torch 记账行(存在时给出真拆分)
      if (found.npuHbmGiB == null && (m = line.match(/#?\s*NPU memory:\s*total=([\d.]+)\s*GiB/i))) found.npuHbmGiB = +m[1];
      if (found.weightsTakeGiB == null && (m = line.match(/model weights take\s*([\d.]+)\s*GiB/i))) found.weightsTakeGiB = +m[1];
      if (found.nonTorchGiB == null && (m = line.match(/non_torch_memory takes\s*([\d.]+)\s*GiB/i))) found.nonTorchGiB = +m[1];
      // worker.py:819 显存分解行(逐 worker 一条,PP/TP 各不相同):
      //   Free memory on device (60.59/60.96 GiB) on startup. Desired GPU memory utilization is
      //   (0.88, 53.64 GiB). Actual usage: 36.35 GiB for weights, 0.92 GiB for peak activation,
      //   0.49 GiB for non-torch memory, 0.77 GiB for NPU graph memory. ... Current KV cache
      //   memory: 15.88 GiB. …
      if ((m = line.match(/Free memory on device \(([\d.]+)\/([\d.]+) GiB\)/))) {
        const w = (line.match(/\((Worker_[A-Za-z0-9_]+)\s+pid=\d+\)/) || [])[1] || "";
        const rest = {
          hbmFree: +m[1], hbmTotal: +m[2],
          util: +((line.match(/Desired GPU memory utilization is \(([\d.]+),\s*([\d.]+) GiB\)/) || [])[1] || 0),
          budget: +((line.match(/Desired GPU memory utilization is \(([\d.]+),\s*([\d.]+) GiB\)/) || [])[2] || 0),
          weights: +((line.match(/([\d.]+) GiB for weights/) || [])[1] || 0),
          act: +((line.match(/([\d.]+) GiB for peak activation/) || [])[1] || 0),
          nonTorch: +((line.match(/([\d.]+) GiB for non-torch memory/) || [])[1] || 0),
          kv: +((line.match(/Current KV cache memory:\s*([\d.]+) GiB/) || [])[1] || 0),
        };
        if (rest.hbmTotal && rest.weights && rest.kv) {
          if (!found.memLines) found.memLines = [];
          found.memLines.push(Object.assign({ worker: w }, rest));
        }
      }
      // 服务启动时间戳（首个 INFO/WARNING 行时刻，两种格式：vLLM 默认 MM-DD、
      // 含年份 YYYY-MM-DD）—— CSV 工况库按时间归属服务配置的依据
      if (found.startTime == null && (m = line.match(/(?:^|\s)(?:INFO|WARNING|ERROR)\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})/))) found.startTime = m[1];
      if (found.startTime == null && (m = line.match(/(?:^|\s)(?:INFO|WARNING|ERROR)\s+(\d{2})-(\d{2}) (\d{2}:\d{2}:\d{2})/))) found.startTime = m[1] + '-' + m[2] + ' ' + m[3];
      // 统计行：Running: X reqs, Waiting: Y reqs
      m = line.match(/Running:\s*(\d+)\s*reqs.*Waiting:\s*(\d+)\s*reqs/);
      if (m) {
        const r = +m[1], w = +m[2];
        if (r > maxRunning) maxRunning = r;
        if (w > maxWaiting) maxWaiting = w;
      }
    }

    // non-default args: {...}（权威来源，覆盖逐行结果）
    const ndIdx = text.indexOf('non-default args:');
    if (ndIdx >= 0) {
      const brace = text.indexOf('{', ndIdx);
      if (brace >= 0 && brace - ndIdx < 40) {   // '{' 紧随其后（避免误抓远处括号）
        const nd = scanPyDict(text, brace);
        const v = pyVal;
        const int = k => { const x = v(nd[k]); return (typeof x === 'number' && isFinite(x) && x > 0) ? x : undefined; };
        if (int('max_num_batched_tokens') != null) found.mnbt = int('max_num_batched_tokens');
        if (int('max_num_seqs') != null) found.mns = int('max_num_seqs');
        if (int('max_model_len') != null) found.mml = int('max_model_len');
        if (int('long_prefill_token_threshold') != null) found.longTh = int('long_prefill_token_threshold');
        if (int('max_num_partial_prefills') != null) found.maxPP = int('max_num_partial_prefills');
        if (int('block_size') != null) found.blockSize = int('block_size');
        if (int('data_parallel_size') != null) found.dp = int('data_parallel_size');
        if (int('tensor_parallel_size') != null) found.tp = int('tensor_parallel_size');
        if (int('pipeline_parallel_size') != null) found.pp = int('pipeline_parallel_size');
        if (int('expert_parallel_size') != null) found.ep = int('expert_parallel_size');
        if (int('nnodes') != null) found.nnodes = int('nnodes');
        if (nd.enable_expert_parallel != null) {
          const x = v(nd.enable_expert_parallel);
          if (typeof x === 'boolean') found.enableEP = x;
        }
        if (nd.kv_transfer_config != null) {
          const kvc = String(nd.kv_transfer_config);
          found.pdHint = 'disagg';
          if (/kv_role['\"]?\s*[:=]\s*['\"]kv_producer/i.test(kvc) || /engine_id['\"]?\s*[:=]\s*['\"]prefill/i.test(kvc))
            found.kvRole = 'producer';
          else if (/kv_role['\"]?\s*[:=]\s*['\"]kv_consumer/i.test(kvc) || /engine_id['\"]?\s*[:=]\s*['\"]decode/i.test(kvc))
            found.kvRole = 'consumer';
          const prefRaw = extractNamedDict(kvc, 'prefill');
          const decRaw = extractNamedDict(kvc, 'decode');
          if (prefRaw) found.pParallel = parseParallelBlock(prefRaw);
          if (decRaw) found.dParallel = parseParallelBlock(decRaw);
        }
        if (nd.enable_prefix_caching != null) {
          const x = v(nd.enable_prefix_caching);
          if (typeof x === 'boolean') found.prefixCaching = x;
        }
        if (nd.enable_chunked_prefill != null) {
          const x = v(nd.enable_chunked_prefill);
          if (typeof x === 'boolean') found.chunked = x;
        }
        if (nd.gpu_memory_utilization != null) {
          const x = v(nd.gpu_memory_utilization);
          if (typeof x === 'number') found.gpuMemUtil = x;
        }
        if (nd.quantization != null) { const x = v(nd.quantization); if (typeof x === 'string') found.quantization = x; }
        if (nd.model != null) { const x = v(nd.model); if (typeof x === 'string') found.model = x; }
        // MTP spec(speculative_config 嵌套 dict)/ async 调度(non-default args 为权威源)
        if (nd.speculative_config != null) {
          const sc = String(nd.speculative_config);
          const sm = sc.match(/num_spec(?:ulative)?_tokens['\":\s]+(\d+)/);
          if (sm) found.specTokens = +sm[1];
        }
        if (nd.async_scheduling != null) {
          const x = v(nd.async_scheduling);
          if (typeof x === 'boolean') found.asyncSched = x;
        }
      }
    }

    if (!found.pdHint) found.pdHint = found.kvRole ? 'disagg' : 'colocated';
    // enable_expert_parallel=True → EP = DP × TP（各侧用自己的 DP/TP）
    if (found.enableEP) found.ep = (found.dp || 1) * (found.tp || 1);
    const fromTop = {};
    if (found.dp != null) fromTop.dp = found.dp;
    if (found.tp != null) fromTop.tp = found.tp;
    if (found.pp != null) fromTop.pp = found.pp;
    if (found.ep != null) fromTop.ep = found.ep;
    found.pParallel = mergePar(Object.assign({}, fromTop), found.pParallel);
    found.dParallel = mergePar(Object.assign({}, fromTop), found.dParallel);
    if (found.enableEP) {
      const fillEp = par => {
        if (!par) return;
        par.ep = (par.dp || found.dp || 1) * (par.tp || found.tp || 1);
      };
      fillEp(found.pParallel);
      fillEp(found.dParallel);
    }
    if (!Object.keys(found.pParallel).length) delete found.pParallel;
    if (!Object.keys(found.dParallel).length) delete found.dParallel;

    const stats = { maxRunning: maxRunning, maxWaiting: maxWaiting, nLines: lines.length };
    return { found: found, stats: stats };
  }

  // ---------- aisbench 实测结果文本（.txt / .log / .md 等）----------
  // 从文本形式的压测结果中提取聚合统计，用于「aisbench 测试结果」面板、观测基准参照
  // 与 ISL / OSL / TPOT 锚定。支持四种形态：
  //  0) aisbench.log 打屏 box 表（│ 分隔 + ╒╞╘ 边框，"Performance Results of task:" 后）：
  //       │ Performance Parameters │ Stage │ Average │ Min │ Max │ Median │ P75 │ P90 │ P99 │ N │
  //       │ E2EL                   │ total │ 158312.5113 ms │ … │ 256 │
  //       （Common Metric 表：│ 名称 │ Stage │ Value │ —— Benchmark Duration / Max Concurrency /
  //         Request Throughput / Prefill·Input·Output·Total Token Throughput…）
  //  1) aisbench 汇总表（转置 markdown 表格：表头 = 指标列名，首列 = 统计量）：
  //       |          | E2E(ms) | TPOT(ms) | InputTokens | OutputTokens | OutputTokenThroughput |
  //       | Average  | 75356.9 | 478.1    | 73.3        | 129.6        | 13.72                 |
  //       | Median   | …       |
  //     总体指标（Common Metrics）列只有一行 value（或独立单行表）：
  //       | Benchmark Duration | Total Requests | … | Total Token Throughput |
  //       | 450211.6           | 12221          | … | 54555.2                |
  //  2) 常规 markdown 表格（首列 = 指标名，表头列 = mean/P50/…）
  //  3) 键值行（aisbench / vllm benchmark 输出）：
  //       TTFT mean=0.76 p50=0.72 p90=1.13 p99=1.40
  //       Throughput: 2150.45 token/s
  // 返回 { n, throughput,
  //        ttft/tpot/e2e/decode/itl: {mean,min,max,p50,p75,p90,p99,n?,unit,label?}, // 每请求延迟（s/ms）
  //        isl/osl: {…},                            // 每请求输入/输出 token 数（实测）
  //        reqTput: {…},                            // 每请求输出吞吐（token/s）
  //        common: {dur,n,nFailed,nSuccess,reqTput,totIn,preTput,inTput,totOut,
  //                 outTput,totTput,concAvg,maxConc},
  //        requestRate }                            // Request Rate 基准（开环=rr，闭环=请求吞吐）
  // label = box 表原始指标名（E2EL/InputTokens…，面板显示用）；未识别到任何数据时返回 null。
  function parseAisbenchText(text) {
    if (typeof text !== 'string' || !text) return null;
    const out = {};
    const common = {};
    const lines = text.split(/\r?\n/);
    const toNum = s => { const x = parseFloat(String(s).replace(/,/g, '')); return isFinite(x) ? x : null; };
    const hasDigit = s => /^-?[\d.,]+\s*$/.test(s);

    // 每请求指标关键词 → 归一化名（顺序即优先级，避免 "TTFT P50" 被 latency 类规则抢先；
    // OutputTokenThroughput 需先于 OutputTokens / throughput 判定）
    const KEYS = [
      [/ttft|first[\s_-]*token|首字/i, 'ttft'],
      [/tpot|per[\s_-]*output[\s_-]*token|itl|inter[\s_-]*token/i, 'tpot'],
      [/e2e|end[\s_-]*to[\s_-]*end|端到端|request\s*latency|总时延|总延迟/i, 'e2e'],
      [/decode|生成耗时|解码/i, 'decode'],
      [/output[\s_-]*token[\s_-]*throughput/i, 'reqTput'],
      [/input[\s_-]*tokens?|输入[\s_-]*token/i, 'isl'],
      [/output[\s_-]*tokens?\b(?!.*throughput)/i, 'osl'],
      [/throughput|吞吐/i, 'throughput'],
      [/concurren|并发/i, 'conc'],
    ];
    const keyOf = s => { for (let i = 0; i < KEYS.length; i++) if (KEYS[i][0].test(s)) return KEYS[i][1]; return null; };
    // 总体指标（Common Metrics）关键词 → 归一化名（比 KEYS 更具体的组合词，优先判定）。
    // Prefill 与 Input Token Throughput 是两个不同指标（分别归 preTput / inTput）；
    // Concurrency（均值）/ Max Concurrency（客户端 -c）也各自独立
    const COMMON = [
      [/benchmark[\s_-]*duration|压测时长/i, 'dur'],
      [/max[\s_-]*concurren/i, 'maxConc'],
      [/^concurren|平均并发/i, 'concAvg'],
      [/failed[\s_-]*requests?|失败请求/i, 'nFailed'],
      [/success(?:ful)?[\s_-]*requests?|成功请求/i, 'nSuccess'],
      [/request[\s_-]*throughput/i, 'reqTput'],
      [/total[\s_-]*input[\s_-]*tokens?/i, 'totIn'],
      [/prefill[\s_-]*token[\s_-]*throughput/i, 'preTput'],
      [/input[\s_-]*token[\s_-]*throughput/i, 'inTput'],
      [/total[\s_-]*(?:generated|output)[\s_-]*tokens?/i, 'totOut'],
      [/output[\s_-]*token[\s_-]*throughput/i, 'outTput'],
      [/total[\s_-]*token[\s_-]*throughput/i, 'totTput'],
      [/total[\s_-]*requests?|请求总数/i, 'n'],
    ];
    const commonKeyOf = s => { for (let i = 0; i < COMMON.length; i++) if (COMMON[i][0].test(s)) return COMMON[i][1]; return null; };
    // 统计量行名 → 归一化（转置表首列 / 常规表表头列 / box 表表头列）
    const statOf = s => {
      const w = String(s).toLowerCase().trim();
      let m = w.match(/^p(\d{1,2})$/);
      if (m) return 'p' + (+m[1]);
      if (/^(average|avg|mean)$/.test(w)) return 'mean';
      if (/^min/.test(w)) return 'min';
      if (/^(median|p50)$/.test(w)) return 'p50';
      if (/^max/.test(w)) return 'max';
      if (/^value$/.test(w)) return 'value';
      if (/^n$/.test(w)) return 'n';       // box 表样本数列
      return null;
    };
    const unitOf = s => { const m = String(s).match(/\((ms|s)\)/i); return m ? (/ms/i.test(m[1]) ? 'ms' : 's') : null; };

    // ---- 形态 0：aisbench.log 打屏 box 表（│ 分隔、╒╞╘ 边框）----
    // Performance Parameters 表：首列 = 指标名（E2EL/TTFT/TPOT/ITL/InputTokens/OutputTokens/
    //   OutputTokenThroughput…），其余列按表头映射 Average/Min/Max/Median/P75/P90/P99/N
    //   （Stage 列无统计量名，自然跳过）。E2EL = 单请求端到端耗时（对应其他形态的 E2E），
    //   ITL 独立于 TPOT（键值行形态里 ITL 视作 TPOT 近似，box 表里两者并列、分开存）。
    // Common Metric 表：首列 = 总体指标名，单 Value 列。
    // box 行与边框行都记入 boxUsed，键值行分支不再重复处理（否则请求级
    // OutputTokenThroughput 会被误当总体 Output Token Throughput）。
    const boxUsed = new Set();
    const isBoxRow = l => l.trim().charAt(0) === '│';
    const isBoxBorder = l => { const t = l.trim(); return t.length > 0 && /^[─-╿\s]+$/.test(t); };
    // 底边框（╘╚└ 开头）= 表结束：aisbench 打屏里 Performance Parameters 表与
    // Common Metric 表首尾相接（╘══╛ 紧跟 ╒══╕，无空行），必须在此断开
    const isBoxCap = l => { const t = l.trim(); return t.length > 0 && '╘╚└'.includes(t.charAt(0)); };
    const boxCells = l => {
      const cs = l.split('│').map(c => c.trim());   // 首尾 │ 各切出一个空串 → 去掉
      if (cs.length && cs[0] === '') cs.shift();
      if (cs.length && cs[cs.length - 1] === '') cs.pop();
      return cs;
    };
    const BOX_KEYS = [
      [/^e2el?$/i, 'e2e'], [/^ttft$/i, 'ttft'], [/^tpot$/i, 'tpot'], [/^itl$/i, 'itl'],
      [/^input\s*tokens?$/i, 'isl'], [/^output\s*tokens?$/i, 'osl'],
      [/^output\s*token\s*throughput$/i, 'reqTput'],
    ];
    const boxKeyOf = s => { s = String(s).trim(); for (let i = 0; i < BOX_KEYS.length; i++) if (BOX_KEYS[i][0].test(s)) return BOX_KEYS[i][1]; return keyOf(s); };
    const applyBoxUnit = (box, sampleCell) => {
      if (/token\/s/.test(sampleCell)) { box.unit = 'token/s'; return; }
      const um = String(sampleCell).match(/(?:^|\s)(ms|s)(?:\s|$)/);
      if (um) box.unit = um[1].toLowerCase() === 'ms' ? 'ms' : 's';
    };
    for (let i = 0; i < lines.length; i++) {
      if (!isBoxRow(lines[i])) continue;
      let j = i, header = null;
      const rows = [];
      while (j < lines.length && (isBoxRow(lines[j]) || isBoxBorder(lines[j]))) {
        if (isBoxRow(lines[j])) {
          const cells = boxCells(lines[j]);
          if (!header) header = cells; else rows.push(cells);
        } else if (isBoxCap(lines[j])) {
          boxUsed.add(j); j++; break;            // 底边框收尾 → 本表结束
        }
        boxUsed.add(j);
        j++;
      }
      i = j - 1;
      if (!header || !rows.length) continue;
      const colStat = {};                          // 列号 → 统计量
      header.forEach((c, ci) => {
        const st = statOf(c);
        if (st) colStat[ci] = st;
      });
      const statCols = Object.keys(colStat).map(Number);
      if (statCols.length >= 2) {
        // Performance Parameters 表（每请求指标分布）
        for (const cells of rows) {
          const k = boxKeyOf(cells[0] || '');
          if (!k || k === 'throughput' || k === 'conc') continue;
          const box = out[k] = out[k] || {};
          box.label = String(cells[0]).trim();
          for (const ci of statCols) {
            const v = toNum(cells[ci]);
            if (v != null && box[colStat[ci]] == null) box[colStat[ci]] = v;
          }
          if (box.unit == null) applyBoxUnit(box, cells[statCols[0]] || '');
        }
      } else if (statCols.length === 1) {
        // Common Metric 表（总体指标）；也可能是只有单列统计量的请求级 box 表 → 兜底
        const ci = statCols[0];
        for (const cells of rows) {
          const v = toNum(cells[ci]);
          if (v == null) continue;
          const ck = commonKeyOf(cells[0] || '');
          if (ck) { if (common[ck] == null) common[ck] = v; continue; }
          const k = boxKeyOf(cells[0] || '');
          if (!k || k === 'throughput' || k === 'conc') continue;
          const box = out[k] = out[k] || {};
          box.label = String(cells[0]).trim();
          if (box[colStat[ci]] == null) box[colStat[ci]] = v;
          if (box.unit == null) applyBoxUnit(box, cells[ci] || '');
        }
      }
    }

    // markdown 表格 → 矩阵（多个表用空行分隔，全部收集）
    const mdRows = [];
    for (const l of lines) {
      if (/^\s*\|.*\|\s*$/.test(l)) {
        mdRows.push(l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
      } else if (mdRows.length && !/^\s*$/.test(l)) {
        break;  // 表格被打断
      }
    }
    const isSepRow = row => row.length && row.every(c => /^:?-{2,}:?$/.test(c) || c === '');

    if (mdRows.length >= 2) {
      for (let h = 0; h < mdRows.length - 1; h++) {
        const head = mdRows[h];
        if (isSepRow(head)) continue;

        // 方向 A：转置汇总表 —— 表头列名是指标名（E2E / TPOT / InputTokens / Benchmark Duration…）
        // 注：首列也可能是指标名（如 | Benchmark Duration | Total Requests | 单行表无行标签列）
        const metricCols = [];   // [colIdx, 列名]
        for (let ci = 0; ci < head.length; ci++) {
          const cell = head[ci] || '';
          if (cell && (commonKeyOf(cell) || keyOf(cell))) metricCols.push([ci, cell]);
        }
        if (metricCols.length >= 2) {
          let r = h + 1;
          while (r < mdRows.length && isSepRow(mdRows[r])) r++;
          const dataRows = [];   // [统计量, 行]
          for (; r < mdRows.length; r++) {
            const row = mdRows[r];
            let st = statOf(row[0] || '');
            if (!st && hasDigit(row[0] || '')) st = 'value';   // 无行头的数据行 → value
            if (!st) break;   // 表边界（下一表头或其他内容）
            dataRows.push([st, row]);
          }
          for (const mc of metricCols) {
            const vals = {};   // 统计量 → 数值
            for (const dr of dataRows) {
              const v = toNum(dr[1][mc[0]]);
              if (v != null && vals[dr[0]] == null) vals[dr[0]] = v;
            }
            if (!Object.keys(vals).length) continue;
            // 归属按列的多行性：有 value 之外统计行（mean/min/p50…）= 每请求指标
            // （含请求级 OutputTokenThroughput 列）；只有 value 行 = 总体指标
            // （请求级与总体的 "Output Token Throughput" 同名不同义，靠此区分）
            const hasMulti = Object.keys(vals).some(s => s !== 'value');
            let k = null, ck = null;
            if (hasMulti) {
              k = keyOf(mc[1]);
              if (!k || k === 'throughput' || k === 'conc') { ck = commonKeyOf(mc[1]); k = null; }
            } else {
              ck = commonKeyOf(mc[1]);
              if (!ck) k = keyOf(mc[1]);
            }
            if (k) {
              const box = out[k] = out[k] || {};
              for (const s in vals) if (box[s] == null) box[s] = vals[s];
              const u = unitOf(mc[1]);
              if (u) box.unit = u;
            } else if (ck) {
              if (vals.value != null) common[ck] = vals.value;
              else if (vals.mean != null) common[ck] = vals.mean;
            }
          }
        }

        // 方向 B：常规表 —— 表头列名是统计量（mean/P50/…），数据行首列是指标名
        const colIdx = {};
        head.forEach((c, ci) => {
          const stat = statOf(c);
          if (stat) colIdx[stat] = ci;
        });
        if (!Object.keys(colIdx).length) continue;
        const ci0 = colIdx.value != null ? colIdx.value : colIdx[Object.keys(colIdx)[0]];
        for (let r = h + 1; r < mdRows.length; r++) {
          const row = mdRows[r];
          if (isSepRow(row)) continue;
          // 首列是总体指标名（| Benchmark Duration | 450211.6 | 单行表形态）
          const ck = commonKeyOf(row[0] || '');
          if (ck && row.slice(1).some(hasDigit) && common[ck] == null) {
            const v = toNum(row[ci0]);
            if (v != null) { common[ck] = v; continue; }
          }
          const k = keyOf(row[0] || '');
          if (!k || k === 'throughput' || k === 'conc') continue;
          if (!row.slice(1).some(hasDigit)) continue;
          const st = out[k] = out[k] || {};
          const um = unitOf(row[0]);
          if (um) st.unit = um;
          for (const stat in colIdx) {
            const v = toNum(row[colIdx[stat]]);
            if (v != null && st[stat] == null) st[stat] = v;
          }
        }
      }
    }

    // 键值行：含指标关键词的行内提取 (mean|avg|pNN|min|max)[:] value
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      if (boxUsed.has(li)) continue;                            // box 表行已在上面处理
      if (line.indexOf('|') >= 0 && mdRows.length) continue;   // 表格行已处理
      const ck = commonKeyOf(line);
      if (ck) {   // 总体指标键值行（Benchmark Duration: 450211.6 ms / Total requests: 8124）
        const m = line.match(/([\d.]+)\s*(ms|s(?![a-z]))?/);
        if (m && common[ck] == null) common[ck] = toNum(m[1]);
        continue;
      }
      const k = keyOf(line);
      if (!k) continue;
      if (k === 'throughput') {
        if (out.throughput == null) {
          const m = line.match(/([\d.]+)\s*(?:tokens?\s*\/\s*s|tokens?\s*\/\s*sec|tok\s*\/\s*s|tokens?\/s)/i);
          if (m) out.throughput = toNum(m[1]);
        }
        continue;
      }
      if (k === 'conc') continue;
      const re = /(mean|avg|average|p(\d{1,2})|min|max)\s*[:=]?\s*([\d.]+)\s*(ms|s(?![a-z]))?/gi;
      let m;
      while ((m = re.exec(line))) {
        const st = out[k] = out[k] || {};
        const stat = m[2] ? 'p' + (+m[2]) : (m[1].toLowerCase() === 'avg' || m[1].toLowerCase() === 'average' ? 'mean' : m[1].toLowerCase());
        if (st[stat] == null) st[stat] = toNum(m[3]);
        if (m[4]) st.unit = m[4].toLowerCase() === 'ms' ? 'ms' : 's';
      }
    }

    // 请求数（多处形态都试一遍；总体表优先）
    if (out.n == null) {
      if (common.n != null) out.n = common.n;
      else if (common.nSuccess != null) out.n = common.nSuccess;
      else {
        const m = text.match(/(?:total|successful|completed)?\s*requests?\s*[:=]?\s*(\d[\d,]*)/i);
        if (m) out.n = toNum(m[1]);
      }
    }
    if (Object.keys(common).length) out.common = common;
    if (out.throughput == null && common.outTput != null) out.throughput = common.outTput;
    // TPOT 常以 ms 报告，未标注单位时默认 ms；其余默认 s
    if (out.tpot && !out.tpot.unit) out.tpot.unit = 'ms';
    if (out.itl && !out.itl.unit) out.itl.unit = 'ms';
    ['ttft', 'e2e', 'decode'].forEach(k => { if (out[k] && !out[k].unit) out[k].unit = 's'; });

    // request rate 基准（测试参数配置 · Request Rate）：= 用户配置的 rr（python dict
    // 汇总行 / benchmark args 'rr': N）。闭环压测 rr=0 表示客户端不限速（按 -c 常驻），
    // 如实取 0 —— 不用实测 QPS（Request Throughput）冒充配置速率（两者含义不同）。
    // 无 rr 字段的形态（md 表格 / 键值行）不锚定 Request Rate。
    {
      const m = text.match(/['"]rr['"]\s*:\s*['"]?([\d.]+)/);
      if (m) out.requestRate = toNum(m[1]);
    }
    // python dict 汇总行兜底（box 表 / Common Metric 表缺失时）：max_cc / total_req
    // （测试参数配置 · Max Concurrency / Request Num 的实测基准）
    {
      const mc = text.match(/['"]max_cc['"]\s*:\s*['"]?(\d+)/);
      if (mc && common.maxConc == null) common.maxConc = toNum(mc[1]);
      const tr = text.match(/['"]total_req['"]\s*:\s*['"]?([\d.]+)/);
      if (tr && common.n == null) { common.n = toNum(tr[1]); if (out.n == null) out.n = common.n; }
      if (Object.keys(common).length) out.common = common;
    }

    const METRICS = ['ttft', 'tpot', 'e2e', 'decode', 'itl', 'isl', 'osl', 'reqTput'];
    const hasStat = METRICS.some(k => out[k] && Object.keys(out[k]).length > 1);
    if (!hasStat && out.throughput == null && !Object.keys(common).length) return null;
    // 只剩 unit 字段的空壳清掉
    METRICS.forEach(k => {
      if (out[k] && !Object.keys(out[k]).some(x => x !== 'unit')) delete out[k];
    });
    return out;
  }

  // ---------- aisbench_result.csv 工况库 ----------
  // aisbench 客户端按时间累积写入的历史轮次表：每行 = 一轮压测的聚合结果。
  // 这是多工况联合校准（engine.calibrateJoint）的数据源——同服务器不同 cc /
  // 请求数 / 服务配置（按时间归属服务日志时间轴）的轮次构成工况库，覆盖
  // 不同批宽 w = min(cc, mns) 与不同 mnbt 的 (TTFT, TPOT) 观测点。
  // 列名（Qwen3.5-27B 实测导出）：model_name, current_time, input_len, output_len,
  //   total_req, max_cc, cc, rr, TTFT avg(ms), TTFT P90, TPOT avg(ms),
  //   TPOT SLO_P90, E2E_time(s), output_throughput, …, E2EL avg(ms)
  // 99999 / 9999 占位行（表头对齐用）跳过。不做 ISL/OSL 负载过滤——需要当前
  // 锚定值，属 app 层职责（8k1k 等异负载行原样返回，由 UI 标记剔除）。
  // 返回 { rows, skipped }；rows: [{ time, cc, n, isl, osl, rr, ttft(s), tpot(s),
  //   tpotP90(s), duration(s), e2e(s), outTput }]（延迟统一到秒）；不识别返回 null。
  function parseCsvRows(text) {
    if (typeof text !== 'string' || !text) return null;
    const lines = text.split(/\r?\n/);
    let hi = -1, head = null;
    for (let i = 0; i < Math.min(lines.length, 40); i++) {
      const cs = lines[i].split(',').map(c => c.trim());
      if (cs.indexOf('current_time') >= 0 && cs.some(c => /^tpot/i.test(c))) { hi = i; head = cs; break; }
    }
    if (hi < 0) return null;
    const col = name => head.findIndex(c => c.toLowerCase() === name.toLowerCase());
    const ciTime = col('current_time'), ciIsl = col('input_len'), ciOsl = col('output_len');
    const ciN = col('total_req'), ciCc = col('cc'), ciRr = col('rr');
    const ciTtft = head.findIndex(c => /^ttft\s*avg/i.test(c));
    const ciTpot = head.findIndex(c => /^tpot\s*avg/i.test(c));
    const ciTpotP90 = head.findIndex(c => /^tpot.*p90/i.test(c));
    const ciDur = col('E2E_time');
    const ciE2el = head.findIndex(c => /^e2el\s*avg/i.test(c));
    const ciTput = col('output_throughput');
    const num = v => { const x = parseFloat(String(v).replace(/,/g, '')); return isFinite(x) ? x : null; };
    const rows = [];
    let skipped = 0;
    for (let i = hi + 1; i < lines.length; i++) {
      const l = lines[i];
      if (!l || !l.trim()) continue;
      const cs = l.split(',');
      if (cs.length < head.length - 2) { skipped++; continue; }
      const g = j => (j >= 0 && j < cs.length) ? String(cs[j]).trim() : '';
      // 99999 / 9999 占位值（表头对齐 / 未填字段，aisbench 用 9 填满位）跳过
      const PLACEHOLDER = /^(99999|9999)(\.0+)?$/;
      if (PLACEHOLDER.test(g(ciIsl)) || PLACEHOLDER.test(g(ciN)) || PLACEHOLDER.test(g(ciTtft))) { skipped++; continue; }
      const time = g(ciTime);
      const cc = num(g(ciCc)), n = num(g(ciN));
      if (!/\d{4}-\d{2}-\d{2}/.test(time) || !(cc > 0) || !(n > 0)) { skipped++; continue; }
      rows.push({
        time: time,
        cc: cc, n: Math.round(n),
        isl: num(g(ciIsl)), osl: num(g(ciOsl)), rr: num(g(ciRr)),
        ttft: num(g(ciTtft)) / 1000, tpot: num(g(ciTpot)) / 1000,
        tpotP90: num(g(ciTpotP90)) / 1000,
        duration: num(g(ciDur)), e2e: num(g(ciE2el)) / 1000,
        outTput: num(g(ciTput)),
      });
    }
    return rows.length ? { rows: rows, skipped: skipped } : null;
  }

  // ---------- CSV 行 × 服务日志时间轴归属 ----------
  // CSV 行时间戳标记压测时刻，但不含当轮服务配置（mnbt/mns）——配置由服务日志
  // （启动时刻 + 参数）构成的时间轴决定：每行归属「最后一个 startTime ≤ 行时刻」
  // 的服务配置（重启服务改参后，旧配置的轮次不再出现）。
  // 服务日志时间戳通常无年份（INFO MM-DD HH:MM:SS），年份取 CSV 行时间的众数
  // （同一 CSV 基本同年；跨年边界场景不入库）。
  // rows: parseCsvRows 的 rows；svcs: [{ startTime, mnbt, mns, name }]（startTime
  //   为 parseServiceLog().found.startTime）。
  // 返回 [{ row, svc }]：svc = null 表示行时刻早于全部服务启动（前一次部署的
  //   历史轮次，配置未知，UI 标记剔除）。
  function attributeCsvRows(rows, svcs) {
    const yearCnt = {};
    for (const r of (rows || [])) {
      const y = String(r.time).slice(0, 4);
      if (/^\d{4}$/.test(y)) yearCnt[y] = (yearCnt[y] || 0) + 1;
    }
    let year = null, best = 0;
    for (const y in yearCnt) if (yearCnt[y] > best) { best = yearCnt[y]; year = y; }
    year = year || String(new Date().getFullYear());
    const norm = st => {
      st = String(st || '');
      if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(st)) return st;   // 已含年份
      const m = st.match(/^(\d{2})-(\d{2}) (\d{2}:\d{2}:\d{2})$/);
      return m ? year + '-' + m[1] + '-' + m[2] + ' ' + m[3] : null;
    };
    const tl = [];
    for (const s of (svcs || [])) {
      const t = norm(s && s.startTime);
      if (t) tl.push({ t: t, svc: s });
    }
    tl.sort((a, b) => (a.t < b.t ? -1 : a.t > b.t ? 1 : 0));
    return (rows || []).map(r => {
      let own = null;
      for (const e of tl) { if (r.time >= e.t) own = e.svc; else break; }
      return { row: r, svc: own };
    });
  }

  return {
    parseAisbenchHtml: parseAisbenchHtml,
    parseServiceLog: parseServiceLog,
    parseAisbenchText: parseAisbenchText,
    parseCsvRows: parseCsvRows,
    attributeCsvRows: attributeCsvRows,
    scanPyDict: scanPyDict,
    pyVal: pyVal,
  };
});
