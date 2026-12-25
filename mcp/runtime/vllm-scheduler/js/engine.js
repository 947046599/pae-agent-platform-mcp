// engine.js — vllm-ascend 请求调度仿真引擎（V1 统一调度语义）
// 语义依据：本仓库 02/06/07 篇文档 + vllm-src e473e903 + vllm-ascend-src 5a8e3200
//
// 仿真语义（与源码对应关系）：
//  - 统一抽象：computed 计数模型，无 prefill/decode 阶段之分。喂入第 isl 个 token 时
//    产出第 1 个输出 token；此后每步喂 1 个产出 1 个；完成时共喂 isl+osl-1 个。
//  - 每步先 RUNNING（decode 1 tok/req，保 TPOT），后 WAITING（剩余预算收新 prefill，保 TTFT）。
//  - 抢占：全量重算。FCFS 抢 running 队尾；computed=0；replayTarget=isl+output-1
//    （已生成的 output 要作为上下文重新喂入）；prepend 回 waiting 队头；本步有抢占不再收新请求。
//  - long_prefill_token_threshold = 单次调度 chunk 上限（vllm-src scheduler.py:598/:994 语义）。
//  - max_num_partial_prefills = 跨步部分 prefill 段数上限；昇腾强制 1（platform.py:697，
//    ROCm 优化参数），即长请求不能分多步喂，预算不够整段就等。
//  - chunked prefill 关闭：整段放不进预算不收（scheduler.py:999-1005）。
//  - KV 以 block 为粒度（block_size=16）；WAITING 准入做 full-ISL 块检查，不足时抢
//    running 队尾（一次），仍不足则本步不收。
//  - 步时模型（近似）：stepDur = fixedOverhead + perToken × nScheduledTokens。
//    说明：产出守恒对任意步时自洽，(fixed, perToken) 存在一个观测无法确定的自由度；
//    标定用「TTFT 快样本方程 + 70% 吞吐利用率锚」迭代求解，用户可覆盖（tpot 假设）。
//  - 简化项：异步调度重叠、spec decode、前缀缓存跨请求共享、DP 多 rank 均衡均未建模；
//    前缀缓存仅影响抢占恢复的 computed 起点（prefixHit 比例）。
(function (root, factory) {
  if (typeof module !== 'undefined' && module.exports) module.exports = factory();
  else root.VPE = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ---------- 工具 ----------
  function quantile(sorted, p) {
    if (!sorted.length) return 0;
    const i = Math.min(sorted.length - 1, Math.floor(p * sorted.length));
    return sorted[i];
  }
  function sortedCopy(a) {
    const b = a.slice();
    b.sort((x, y) => x - y);
    return b;
  }
  function meanOf(a) {
    if (!a.length) return 0;
    let s = 0;
    for (const x of a) s += x;
    return s / a.length;
  }
  // 确定性伪随机（每请求稳定，重仿真不漂移）
  function rand01(seed) {
    let x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  }

  // ---------- 观测并发曲线：阶梯信号 + 前缀积分（时间加权平均查询） ----------
  function ConcProfile(pts) {
    this.t = pts.map(p => p[0]);
    this.c = pts.map(p => p[1]);
    this.cum = [0];
    for (let k = 0; k < pts.length - 1; k++) {
      this.cum.push(this.cum[k] + this.c[k] * Math.max(0, this.t[k + 1] - this.t[k]));
    }
  }
  ConcProfile.prototype.valueAt = function (x) {
    const n = this.t.length;
    if (!n) return 0;
    if (x <= this.t[0]) return this.c[0];
    if (x >= this.t[n - 1]) return this.c[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (this.t[mid] <= x) lo = mid; else hi = mid; }
    return this.cum[lo] + this.c[lo] * (x - this.t[lo]);
  };
  ConcProfile.prototype.avg = function (t0, t1) {
    if (t1 <= t0) return this.valueAt(t0);
    return (this.valueAt(t1) - this.valueAt(t0)) / (t1 - t0);
  };

  // ---------- 标定：从观测数据反推性能模型参数 ----------
  // ds: { requests: [[arrival, ttft, decodeDur]...], conc: [[t,c]...] }
  // opts: { isl, osl, islCv, tpot, fixedRatio }
  //   isl       — 平均输入长度（aisbench HTML 不含 token 数，需假设，默认 3500）
  //   osl       — 平均输出长度（token）。>0 = 测试侧显式设定（输出等长 what-if）；
  //               0 = 按观测 decode 时长 ÷ TPOT 逐请求推导
  //   islCv     — 输入长度变异系数（默认 0.2，决定长短请求混合程度）
  //   tpot      — 请求视角平均步时假设（≈TPOT，秒）。aisbench 数据不含输出 token 数，
  //               (固定开销, 每 token 耗时) 存在观测无法确定的自由度，必须锚定一个。
  //               默认 = TTFT_P50 × 0.5（TTFT 步 ≈ 2×decode 步的经验）
  //   fixedRatio— 步时中固定开销占比（默认 0.5，NPU 集群每步通信/调度开销经验值）
  //
  // 推导链：
  //   OSL_i = decodeDur_i / tpot + 1          （请求经历的步数 = decode 时长/步时）
  //   R_in  = Σ(isl_i+OSL_i) / span            （观测喂入吞吐）
  //   nTokBar = R_in × tpot                    （平均每步 token 数，自洽）
  //   P = tpot×(1-fixedRatio)/nTokBar,  F = tpot×fixedRatio   （F+P×nTokBar = tpot）
  //   模型 TTFT = F + P×(isl+C0)（快样本与满载 decode 并批的单步时长，用于自检）
  function calibrate(ds, opts) {
    opts = opts || {};
    const reqs = ds.requests;
    const N = reqs.length;
    if (!N) return null;
    const islMean = Math.max(16, opts.isl || 3500);
    const oslFixed = (opts.osl > 0) ? Math.round(opts.osl) : 0;
    const islCv = Math.max(0, opts.islCv == null ? 0.2 : opts.islCv);
    const fixedRatio = Math.min(0.95, Math.max(0.05, opts.fixedRatio == null ? 0.5 : opts.fixedRatio));

    const arrT = new Array(N), ttfts = new Array(N), dds = new Array(N);
    let span = 0;
    for (let i = 0; i < N; i++) {
      arrT[i] = reqs[i][0]; ttfts[i] = reqs[i][1]; dds[i] = reqs[i][2];
      const e = reqs[i][0] + reqs[i][1] + reqs[i][2];
      if (e > span) span = e;
    }
    const ttftSorted = sortedCopy(ttfts);
    const ttftP10 = quantile(ttftSorted, 0.10);
    const ttftP50 = quantile(ttftSorted, 0.50);
    const ddSorted = sortedCopy(dds);
    const ddP50 = quantile(ddSorted, .5);
    // E2E = TTFT + Decode 时长（每请求），供基准面板展示
    const e2es = new Array(N);
    for (let i = 0; i < N; i++) e2es[i] = ttfts[i] + dds[i];
    const e2eSorted = sortedCopy(e2es);

    // 并发：峰值 C0 与平均 Cbar
    let C0 = 0, Cbar = 0;
    if (ds.conc && ds.conc.length > 1) {
      for (const p of ds.conc) if (p[1] > C0) C0 = p[1];
      const c = ds.conc;
      let integ = 0;
      for (let i = 0; i < c.length - 1; i++) integ += c[i][1] * (c[i + 1][0] - c[i][0]);
      Cbar = integ / Math.max(1e-9, c[c.length - 1][0] - c[0][0]);
    } else {
      const ev = [];
      for (const r of reqs) { ev.push([r[0], 1]); ev.push([r[0] + r[1] + r[2], -1]); }
      ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      let cur = 0, tPrev = 0, integ = 0;
      for (const e of ev) { integ += cur * (e[0] - tPrev); tPrev = e[0]; cur += e[1]; if (cur > C0) C0 = cur; }
      Cbar = integ / Math.max(1e-9, span);
    }
    C0 = Math.max(1, Math.round(C0));

    // 每请求 ISL（确定性变异，保持长短混合特征）
    const isls = new Array(N);
    for (let i = 0; i < N; i++) {
      const u = (rand01(i + 1) * 2 - 1) * Math.sqrt(3) * islCv; // 均匀 ±√3·cv（方差匹配）
      isls[i] = Math.max(16, Math.round(islMean * (1 + u)));
    }

    // ---- TPOT 锚定 (F, P) ----
    // 无排队数据集：TTFT P50 × 0.5（TTFT 步 ≈ 2×decode 步的经验）。
    // 排队数据集（TTFT P10 > 3s）：TTFT 被排队主导，上述启发式完全失效，
    // 暂按 OSL≈256 假设（dd_P50/256）给出可用初值，UI 提示用户手动锚定。
    const isQueued = ttftP10 > 3;
    const tpotAuto = isQueued
      ? Math.max(0.02, Math.min(ttftP50 * 0.5, ddP50 / 256))
      : Math.max(0.01, ttftP50 * 0.5);
    const tpot = (opts.tpot && opts.tpot > 0) ? opts.tpot : tpotAuto;
    const osls = new Array(N);
    let sumTok = 0;
    for (let i = 0; i < N; i++) {
      osls[i] = oslFixed > 0 ? oslFixed : Math.max(1, Math.round(dds[i] / tpot) + 1);
      sumTok += isls[i] + osls[i];
    }
    const arrSpan = Math.max(1e-9, arrT[N - 1] - arrT[0]);
    const lam = (N - 1) / arrSpan;                 // 观测到达速率
    // 平均每步 token：满载 decode + 每步新到请求的 prefill（闭环/开环通用近似）
    const nTokBar = Math.max(C0 + 16, C0 + lam * tpot * islMean);
    const P = Math.max(1e-8, tpot * (1 - fixedRatio) / nTokBar);
    const F = tpot * fixedRatio;
    const modelTtft = F + P * (islMean + C0);
    // 闭环检测：λ×E2E ≈ C0（到达由完成驱动 = 客户端静态并发压测）
    let e2eMean = 0;
    for (let i = 0; i < N; i++) e2eMean += e2es[i];
    e2eMean /= N;
    const isClosed = (lam * e2eMean) >= 0.85 * C0;
    // 爬坡速率（初始并发建立期）：反映服务端 prefill 准入吞吐
    const rampT = Math.max(1e-9, (arrT[Math.min(C0, N) - 1] || 0) - arrT[0]);
    const lamRamp = Math.min(C0, N) / rampT;

    const oslSorted = sortedCopy(osls);
    // 建议默认参数
    //   mnbt：足够消化观测爬坡速率（爬坡期不人为排队）；否则 vllm 通用默认 8192
    const mnbtNeed = Math.ceil((lamRamp * islMean * tpot + C0) / 1024) * 1024;
    const suggest = {
      mnbt: Math.min(65536, Math.max(8192, mnbtNeed)),
      mml: islMean + quantile(oslSorted, .99) + 256,
      kvTokens: Math.round(1.25 * C0 * (islMean + quantile(oslSorted, .90))),
    };
    return {
      isl: islMean, islCv: islCv, isls: isls, osls: osls, oslFixed: oslFixed, arrT: arrT, nReqs: N,
      // 速度模型：perToken = perTokenDec（兼容字段）；perTokenPre 初始 = perTokenDec
      // （线性近似），导入实测 TTFT 后由 calibrateSpeed 校准拆分（prefill 混跑干扰）
      perToken: P, perTokenDec: P, perTokenPre: P, fixed: F, tpot: tpot, fixedRatio: fixedRatio,
      C0: C0, Cbar: Cbar, nTokBar: nTokBar, modelTtft: modelTtft,
      lam: lam, e2eMean: e2eMean, isClosed: isClosed, isQueued: isQueued, ddP50: ddP50,
      obsTtft: { mean: meanOf(ttfts), p10: ttftP10, p25: quantile(ttftSorted, .25), p50: ttftP50, p75: quantile(ttftSorted, .75), p90: quantile(ttftSorted, .9), p99: quantile(ttftSorted, .99) },
      obsDd: { mean: meanOf(dds), p25: quantile(ddSorted, .25), p50: ddP50, p75: quantile(ddSorted, .75), p90: quantile(ddSorted, .9), p99: quantile(ddSorted, .99) },
      obsE2e: { mean: e2eMean, p25: quantile(e2eSorted, .25), p50: quantile(e2eSorted, .5), p75: quantile(e2eSorted, .75), p90: quantile(e2eSorted, .9), p99: quantile(e2eSorted, .99) },
      obsOsl: { p50: quantile(oslSorted, .5), p90: quantile(oslSorted, .9), p99: quantile(oslSorted, .99) },
      obsSpan: span,
      lamRamp: lamRamp,
      suggest: suggest,
    };
  }

  // ---------- 仿真 ----------
  function simulate(cal, p) {
    const t0 = Date.now();
    // Request Num（测试参数配置）：正数 = 截断数据集前 N 个请求（实测 Total Requests 基准）；
    // 0 / 空 = 数据集全部。截断只影响仿真侧，观测基准面板仍显示全量数据集统计
    const N = p.reqNum > 0 ? Math.max(1, Math.min(p.reqNum | 0, cal.nReqs)) : cal.nReqs;
    const bs = p.blockSize || 16;
    const totalBlocks = Math.max(1, Math.floor(p.kvTokens / bs));
    const mnbt = Math.max(16, p.mnbt | 0);
    const mns = Math.max(1, p.mns | 0);
    const mml = Math.max(64, p.mml | 0);
    const longTh = Math.max(0, p.longTh | 0);        // 单次 chunk 上限，0=不限
    const maxPP = Math.max(1, p.maxPP | 0);          // 昇腾强制 1
    const chunked = !!p.chunked;
    const policy = p.policy || 'fcfs';
    const srfTh = Math.max(1, p.srfTh | 0);
    const longMaxWait = (p.longMaxWaitMs || 0) / 1000;
    const prefixHit = p.prefixCache ? Math.min(1, Math.max(0, p.prefixHit)) : 0;
    // 到达模式：closed = 客户端静态并发压测（到达由完成驱动，aisbench -c N）；
    //          open   = 开环回放（按观测 arrival 时间轴到达）；
    //          rate   = 开环速率驱动（均匀到达，间隔 1/rate，Request Rate 可调）
    const mode = (p.mode === 'open') ? 'open' : (p.mode === 'rate' ? 'rate' : 'closed');
    const rate = Math.max(1e-4, +p.rate || cal.lam || 1);
    const clientC = mode === 'closed' ? Math.max(1, Math.min(N, p.clientC | 0 || cal.C0)) : 0;

    // 请求状态
    const reqs = new Array(N);
    for (let i = 0; i < N; i++) {
      const isl = cal.isls[i];
      const osl = Math.min(Math.max(1, cal.osls[i]), Math.max(1, mml - isl));
      reqs[i] = {
        i: i, arrival: cal.arrT[i], isl: isl, osl: osl,
        replayTarget: isl, computed: 0, output: 0,
        state: 'wait', partials: 0, blocks: 0,
        firstT: null, endT: null, preempts: 0, finish: null,
        phases: [],           // [t0, t1, k] k: 0=wait 1=prefill 2=decode
        preemptTs: [],
      };
    }

    const waiting = [];
    const running = [];
    const steps = [];
    let free = totalBlocks;
    let t = 0, done = 0;
    let breakReason = 'all_done';
    let preemptTotal = 0, cappedTotal = 0;
    const MAX_STEPS = 300000;
    const MAX_TIME = Math.max((cal.obsSpan || 3600) * 40, N / rate * 1.2) + 3600;

    function pushPhase(r, k) { r.phases.push([t, null, k]); }
    function closePhase(r) { const ph = r.phases[r.phases.length - 1]; if (ph && ph[1] == null) ph[1] = t; }
    function schedNeedNew(sched) {
      let n = 0;
      for (let s = 0; s < sched.length; s++) {
        const r = sched[s][0], need = sched[s][1];
        n += Math.ceil((r.computed + need) / bs) - Math.ceil(r.computed / bs);
      }
      return n;
    }

    // 抢占 running 队尾（全量重算语义）。返回回滚的预算量；-1 = 无可抢。
    function preemptVictim(sched) {
      if (!running.length) return -1;
      const v = running.pop();
      let rollback = 0;
      const si = sched.findIndex(s => s[0] === v);
      if (si >= 0) { rollback = sched[si][1]; sched.splice(si, 1); }
      free += v.blocks; v.blocks = 0;
      closePhase(v);
      v.computed = prefixHit > 0
        ? Math.min(v.replayTarget - 1, Math.floor(v.replayTarget * prefixHit / bs) * bs)
        : 0;
      v.replayTarget = v.isl + Math.max(0, v.output - 1);
      v.state = 'wait'; v.partials = 0; v.preempts++; v.preemptTs.push(t);
      pushPhase(v, 0);
      waiting.unshift(v);
      preemptTotal++;
      return rollback;
    }

    let stallSteps = 0, stepCount = 0;
    let launched = 0;  // 已发起数（closed：观测爬坡回放/外推 + clientC 槽位约束；完成即补发）
    function launchReq(r, at) { r.arrival = at; pushPhase(r, 0); waiting.push(r); }
    if (mode === 'closed') t = cal.arrT[0] || 0;

    while (done < N) {
      if (stepCount >= MAX_STEPS) { breakReason = 'max_steps'; break; }
      if (t >= MAX_TIME) { breakReason = 'max_time'; break; }

      // 1. 到达（arrOf：第 i 个请求的到达时刻——rate 模式为均匀间隔 1/rate）
      //    闭环 closedArr：初始发放按观测爬坡——前 rampN 个请求用观测到达时刻回放，
      //    超出 rampN 的按爬坡速率 λ_ramp 外推（aisbench batch_size = 客户端信号量：
      //    Max Concurrency 调到观测 C0 之上时，客户端以同样的初始节奏继续建并发，
      //    而不是被旧测试 -c 的完成反馈封顶在 C0）
      const rampN = Math.min(cal.C0, N);
      const closedArr = i => i < rampN ? cal.arrT[i]
        : (cal.arrT[0] + i / Math.max(1e-9, cal.lamRamp));
      const arrOf = i => mode === 'rate' ? (cal.arrT[0] + i / rate)
        : (mode === 'closed' ? closedArr(i) : cal.arrT[i]);
      if (mode !== 'closed') {
        while (launched < N && arrOf(launched) <= t + 1e-9) {
          launchReq(reqs[launched], arrOf(launched)); launched++;
        }
      } else {
        // 闭环：客户端槽位语义 —— 在途（已发出未完成）不超过 clientC（Max Concurrency）。
        // 到达按观测爬坡回放/外推，槽位占满即止；请求完成 → 槽位释放并立即补发
        // （见 execute 末尾），槽位不留空。
        while (launched < N && launched - done < clientC && closedArr(launched) <= t + 1e-9) {
          launchReq(reqs[launched], closedArr(launched)); launched++;
        }
      }
      // 2. 全空 → 跳到下一到达
      if (!running.length && !waiting.length) {
        if (launched >= N) break;
        t = Math.max(t + 1e-9, arrOf(launched));
        continue;
      }

      // ---- schedule() ----
      let budget = mnbt;
      const sched = [];
      let preempted = false;

      // 3. RUNNING 相：按准入序（decode 优先保持 TPOT 由 FCFS 序自然给出）
      for (let ri = 0; ri < running.length; ri++) {
        const r = running[ri];
        let need;
        if (r.state === 'dec') {
          need = 1;
        } else {
          need = r.replayTarget - r.computed;
          if (longTh > 0 && need > longTh) need = longTh;
          if (need > budget) {
            if (chunked && r.partials < maxPP) need = budget;
            else continue;                            // 整段放不下：等空闲步
          }
        }
        if (need <= 0) continue;
        if (budget < need) break;                     // 预算尽
        budget -= need;
        sched.push([r, need]);
      }

      // 4. RUNNING 相末 KV 检查：不足则抢占 running 队尾
      let needNew = schedNeedNew(sched);
      if (free - needNew < 0) {
        while (free - needNew < 0) {
          const rb = preemptVictim(sched);
          if (rb < 0) break;
          budget += rb;
          needNew = schedNeedNew(sched);
          preempted = true;
        }
      }

      // 5. WAITING 相（本步无抢占才收新请求）
      if (!preempted) {
        if (policy === 'srf' && waiting.length > 1) {
          waiting.sort((a, b) => {
            const ka = (a.isl <= srfTh || (longMaxWait > 0 && t - a.arrival > longMaxWait)) ? 0 : 1;
            const kb = (b.isl <= srfTh || (longMaxWait > 0 && t - b.arrival > longMaxWait)) ? 0 : 1;
            return ka - kb;
          });
        }
        while (waiting.length && running.length < mns && budget > 0) {
          const head = waiting[0];
          const needBlocks = Math.ceil((head.replayTarget + 1) / bs);
          if (free - needNew - needBlocks < 0) {
            break;   // 主仓语义：WAITING 相 KV 不足直接不收（scheduler.py:1100-1107）
          }
          let need = head.replayTarget - head.computed;
          if (longTh > 0 && need > longTh) need = longTh;
          if (need > budget) {
            if (!chunked) break;                       // 关闭切块：整段放不下不收
            if (head.partials >= maxPP) break;          // 昇腾 maxPP=1：等大预算步
            need = budget;
          }
          if (need <= 0) { waiting.shift(); continue; }
          waiting.shift();
          closePhase(head);
          head.state = 'pre';
          head.partials += (need < head.replayTarget - head.computed) ? 1 : 0;
          pushPhase(head, 1);
          budget -= need;
          sched.push([head, need]);
          running.push(head);
        }
        needNew = schedNeedNew(sched);
      }

      // 6. 无调度 → 停滞检测
      if (!sched.length) {
        stallSteps++;
        if (stallSteps > 300) { breakReason = 'stalled'; break; }
        t += 0.01;
        continue;
      }
      stallSteps = 0;

      // ---- execute() ----
      // 双速步时模型：prefill（compute-bound）与 decode（memory-bound）每 token 成本
      // 分离——高并发混跑下 prefill 有效速率远低于理论值（2k2k 实测 ≈ 理论 1/16）。
      // 未校准时 P_pre = P_dec（线性近似，旧行为）；calibrateSpeed 用实测 TTFT/TPOT 校准拆分。
      // pp(mnbt) 幂律批效应：prefill 每 token 成本随单步预算 mnbt 递减（NPU 大 batch
      // 利用率，2k2k 实测 pp(8192) 比 pp(4096) 低 ~18%）——线性模型把 pp 视为常数，
      // 导致 mnbt 翻倍 what-if 方向反转（仿真 +21% vs 实测 -3%，09 篇 §4）。
      // perTokenPre 定义为参考 mnbt（ppRefMnbt）下的成本；ppBeta 为空 = 常数（旧行为）。
      const pd = cal.perTokenDec != null ? cal.perTokenDec : cal.perToken;
      const ppBase = cal.perTokenPre != null ? cal.perTokenPre : cal.perToken;
      const pp = (cal.ppBeta != null && cal.ppRefMnbt > 0)
        ? ppBase * Math.pow(cal.ppRefMnbt / mnbt, cal.ppBeta) : ppBase;
      let nTok = 0, nPre = 0, nDec = 0, nPreReqs = 0;
      for (const s of sched) {
        nTok += s[1];
        if (s[0].state === 'dec') nDec += s[1]; else { nPre += s[1]; nPreReqs++; }
      }
      const stepDur = cal.fixed + pd * nDec + pp * nPre;
      const finishedThisStep = [];

      for (const [r, need] of sched) {
        const b0 = Math.ceil(r.computed / bs);
        r.computed += need;
        const b1 = Math.ceil(r.computed / bs);
        if (b1 > b0) { free -= (b1 - b0); r.blocks = b1; }
        if (r.computed >= r.replayTarget) {          // 产出 1 个 token
          r.output++;
          if (r.output === 1) r.firstT = t + stepDur;
          if (r.state !== 'dec') {                   // prefill 完成/重算恢复完成 → 进入 decode
            closePhase(r); r.state = 'dec';
            pushPhase(r, 2);
          }
          r.replayTarget = r.computed;               // 下一个 token 只需再喂 1 个
          if (r.output >= r.osl || r.isl + r.output >= mml) {
            if (r.isl + r.output >= mml && r.output < r.osl) { r.finish = 'length'; cappedTotal++; }
            else r.finish = 'stop';
            r.endT = t + stepDur;
            closePhase(r);
            r.state = 'done';
            free += r.blocks; r.blocks = 0;
            finishedThisStep.push(r);
            done++;
          }
        }
      }
      for (const r of finishedThisStep) {
        const idx = running.indexOf(r);
        if (idx >= 0) running.splice(idx, 1);
        // 闭环：客户端槽位释放 → 立即发起下一个请求（爬坡期同样生效，槽位不留空；
        // 配合到达相的 launched-done<clientC 约束，在途恒 ≤ Max Concurrency）
        if (mode === 'closed' && launched < N) launchReq(reqs[launched++], r.endT);
      }

      steps.push({
        t: t, dur: stepDur, nTok: nTok, nPre: nPre, nDec: nDec,
        run: running.length + finishedThisStep.length, wait: waiting.length,
        inflight: launched - done,   // 客户端在途并发（已发出未完成；闭环下以 clientC 为上界）
        preq: nPreReqs, dreq: sched.length - nPreReqs,
        free: free, preempt: preempted ? 1 : 0,
      });
      t += stepDur;
      stepCount++;
    }

    // ---- 指标 ----
    const ttfts = [], tpots = [], e2es = [];
    let outTok = 0;
    for (const r of reqs) {
      if (r.finish && r.firstT != null) {
        ttfts.push(r.firstT - r.arrival);
        e2es.push(r.endT - r.arrival);
        if (r.output >= 2) tpots.push((r.endT - r.firstT) / (r.output - 1));
        outTok += r.output;
      }
    }
    ttfts.sort((a, b) => a - b); tpots.sort((a, b) => a - b); e2es.sort((a, b) => a - b);
    const mean = a => { if (!a.length) return 0; let s = 0; for (const x of a) s += x; return s / a.length; };
    const simDur = Math.max(1e-9, t);
    const metrics = {
      n: N, done: done, capped: cappedTotal, preempts: preemptTotal,
      breakReason: breakReason, simDur: simDur,
      ttftMean: mean(ttfts), tpotMean: mean(tpots), e2eMean: mean(e2es),
      ttftP50: quantile(ttfts, .5), ttftP90: quantile(ttfts, .9), ttftP99: quantile(ttfts, .99),
      tpotP50: quantile(tpots, .5), tpotP90: quantile(tpots, .9), tpotP99: quantile(tpots, .99),
      e2eP50: quantile(e2es, .5), e2eP90: quantile(e2es, .9), e2eP99: quantile(e2es, .99),
      throughput: outTok / simDur, outTok: outTok,
      wallMs: Date.now() - t0,
    };
    return { reqs: reqs, steps: steps, metrics: metrics, cal: cal };
  }

  // ---------- 速度模型校准：用实测 TTFT / TPOT 均值做双目标匹配 ----------
  // 导入实测结果后即拥有基准场景（导入的服务化参数 = 实测参数）的 TTFT / TPOT 均值。
  // 未校准的线性步时模型把 prefill / decode 每 token 成本视为相同（P），高并发混跑下
  // prefill 有效速率被严重高估（2k2k 实测 Prefill 吞吐 ≈ 理论 1/16）→ TTFT 系统性偏乐观。
  // 校准原理：P_pre ↑ → prefill 步更长（TTFT↑、decode 步被混跑拉长 TPOT↑）；
  // P_dec ↑ → decode 步更长（TPOT↑ 为主）。两目标耦合，用阻尼固定点迭代联合求解，
  // best（总相对误差最小）保留防发散。校准锁定的是硬件速度模型——之后 what-if 调
  // 服务化参数（mnbt/mns/KV…）只重仿真、不重校准，性能变化的增量全部来自调度机制。
  function calibrateSpeed(cal, params, obs) {
    // obs: { ttftMean, tpotMean }（秒）。缺失 / 仿真无法完成 → 不校准（保持线性近似）
    if (!cal || !obs || !(obs.ttftMean > 0) || !(obs.tpotMean > 0)) return cal;
    let pd = cal.perTokenDec != null ? cal.perTokenDec : cal.perToken;
    let pp = cal.perTokenPre != null ? cal.perTokenPre : cal.perToken;
    let best = null;
    for (let it = 0; it < 6; it++) {
      const c2 = Object.assign({}, cal, { perTokenDec: pd, perTokenPre: pp, perToken: pd });
      const m = simulate(c2, params).metrics;
      if (m.breakReason !== 'all_done' || !(m.ttftMean > 0) || !(m.tpotMean > 0)) break;
      const err = Math.abs(m.ttftMean - obs.ttftMean) / obs.ttftMean
                + Math.abs(m.tpotMean - obs.tpotMean) / obs.tpotMean;
      if (!best || err < best.err) best = { err: err, pd: pd, pp: pp, ttft: m.ttftMean, tpot: m.tpotMean };
      if (err < 0.03) break;   // 两项总相对误差 < 3% 即收敛
      // 阻尼缩放：实测/仿真 比值驱动；P_pre 上界保护（防发散到荒谬值）
      pp = Math.min(pp * Math.pow(obs.ttftMean / m.ttftMean, 0.7), pd * 500);
      pd = Math.max(1e-9, pd * Math.pow(obs.tpotMean / m.tpotMean, 0.4));
    }
    if (best) {
      cal.perTokenDec = best.pd; cal.perTokenPre = best.pp; cal.perToken = best.pd;
      cal.speedCalib = {
        ttft: best.ttft, tpot: best.tpot, err: best.err,
        ratio: best.pp / Math.max(1e-12, best.pd),   // P_pre / P_dec（prefill·decode 成本比）
      };
    }
    return cal;
  }

  // ---------- 多工况联合校准：四参数 (F, pd, ppRef, β) 坐标下降 ----------
  // 为什么需要：单工况只有 TTFT/TPOT 两个可观测量，解不出三个速度参数——(F, pd) 拆分
  // 欠定（F 被钉死 = fixedRatio×TPOT 锚、随锚漂移），pp 被视为常数。单点校准在基准
  // 工况拟合得很好，但离开基准外推（调 mnbt / mns 做 what-if）误差放大——三组 2k2k
  // 实测：TTFT +21% / +30%（09 篇 §3/§4）。联合校准把目标扩展为多工况
  // (参数组合 → 实测 TTFT/TPOT)，同时拟合：
  //   F     = 步固定开销（不再依赖 fixedRatio 假设，由数据决定）
  //   pd    = decode 每 token 成本
  //   ppRef = prefill 每 token 成本 @参考 mnbt（= conditions[0] 的 mnbt，基准工况）
  //   β     = pp 幂律指数：pp(mnbt) = ppRef × (refMnbt/mnbt)^β（NPU 大 batch 批效应）
  // 拟合必须"仿真在环"——CSV 的 TPOT-批宽斜率含混跑 prefill 污染，代数代入会破坏
  // 基准复现（09 篇 §6 实验 1）。坐标下降（步长×0.88/轮）+ 稳健剔除：第一遍全拟合
  // 后剔除残差 > 20 个百分点的工况（退化轮 / 混轮数据）再精拟。
  //
  // conditions: [{ tag, params, obs: { ttftMean, tpotMean } }]，params 为完整仿真参数
  //   （差异通常在 mnbt / mns / clientC / reqNum，来自 CSV 工况库按服务日志时间轴归属）。
  //   conditions[0] 应为基准工况（主导入，ppRef 的参考 mnbt 取它）。
  // opts: { onProgress(info) }——每轮坐标下降回调 { phase, round, loss, params, evals }；
  //   async 函数，轮间让出主线程（UI 进度可刷新；总耗时 ~30-60s，与工况数成正比）。
  // 返回 { ok, cal, report }：cal = 新速度模型（含 ppBeta/ppRefMnbt，what-if 自动启用
  //   pp(mnbt) 幂律）；report = { refMnbt, fitBeta, params:{F,pd,ppRef,beta}, err,
  //   conds:[{tag,errTtft,errTpot,resid,dropped,simfail}], evals, ms }。
  async function calibrateJoint(cal, conditions, opts) {
    opts = opts || {};
    const t0 = Date.now();
    const condsAll = (conditions || []).filter(c => c && c.params && c.obs
      && c.obs.ttftMean > 0 && c.obs.tpotMean > 0);
    if (!cal || condsAll.length < 2) {
      return { ok: false, reason: 'need_conditions', cal: cal, report: null };
    }
    const refMnbt = Math.max(16, condsAll[0].params.mnbt | 0);   // 参考 mnbt = 基准工况
    const simWith = (F, PD, PP, BETA, p) => {
      const c2 = Object.assign({}, cal, {
        fixed: F, perTokenDec: PD, perToken: PD, perTokenPre: PP,
        ppRefMnbt: refMnbt, ppBeta: BETA,
      });
      return simulate(c2, p).metrics;
    };
    // 可行性预检：结构性失败（stalled / 超限）的工况不参与拟合——速度参数改不动
    // 调度死锁（如 mnbt < ISL），硬塞会让整个 loss 恒为惩罚值
    const conds = [], failed = [];
    {
      const PD0 = cal.perTokenDec != null ? cal.perTokenDec : cal.perToken;
      const PP0 = cal.perTokenPre != null ? cal.perTokenPre : cal.perToken;
      for (const c of condsAll) {
        const m = simWith(cal.fixed, PD0, PP0, 0, c.params);
        if (m.breakReason === 'all_done' && m.ttftMean > 0 && m.tpotMean > 0) conds.push(c);
        else failed.push({ tag: c.tag, reason: m.breakReason });
      }
    }
    if (conds.length < 2) {
      return { ok: false, reason: 'sim_fail', cal: cal,
        report: { conds: condsAll.map(c => ({ tag: c.tag, simfail: true })) } };
    }
    // β 可辨识条件：工况库覆盖 ≥2 个不同 mnbt（否则幂律退化，固定 0.13）
    const mnbtSet = {};
    for (const c of conds) mnbtSet[Math.max(16, c.params.mnbt | 0)] = 1;
    const fitBeta = Object.keys(mnbtSet).length >= 2;

    // 修剪损失（pass1）：每次评估内先算全部残差，剔掉最差的 25% 再平均。
    // 历史轮次里常有退化轮（实测 TPOT 被外部干扰打到 2-3 倍，任何速度参数都拟不上），
    // 绝对值均值损失会给它们等权梯度，把 (F, pd) 拉偏后再「连累」健康工况的残差判定
    // （真实 2k2k 数据：基准工况曾因此被误剔）。修剪后退化轮不参与梯度，剔除判定
    // 落在真实离群上。pass2（保留集精拟）不修剪——数据已洗净，全部信息都用上。
    const lossAt = (F, PD, PP, BETA, cs, trim) => {
      const det = [];
      for (const cd of cs) {
        const m = simWith(F, PD, PP, BETA, cd.params);
        if (m.breakReason !== 'all_done' || !(m.ttftMean > 0) || !(m.tpotMean > 0)) {
          return { loss: 1e9, det: det };
        }
        const eT = m.ttftMean / cd.obs.ttftMean - 1, eP = m.tpotMean / cd.obs.tpotMean - 1;
        det.push({ tag: cd.tag, errTtft: eT, errTpot: eP, resid: Math.abs(eT) + Math.abs(eP) });
      }
      let s = 0;
      if (trim && det.length >= 5) {
        const nTrim = det.length >= 8 ? Math.floor(det.length / 4) : 1;
        const rs = det.map(d => d.resid).sort((a, b) => a - b);
        for (let i = 0; i < det.length - nTrim; i++) s += rs[i];
        s /= det.length - nTrim;
      } else {
        for (const d of det) s += d.resid;
        s /= det.length;
      }
      return { loss: s, det: det };
    };

    const coordFit = async (cs, label, init, trim) => {
      let F = init ? init.F : cal.fixed;
      let PD = init ? init.PD : (cal.perTokenDec != null ? cal.perTokenDec : cal.perToken);
      let PP = init ? init.PP : (cal.perTokenPre != null ? cal.perTokenPre : cal.perToken);
      let BETA = init && init.BETA != null ? init.BETA : 0.13;
      let best = lossAt(F, PD, PP, BETA, cs, trim).loss, evals = 1;
      const steps = [F * 0.3, PD * 0.35, PP * 0.35, 0.06];
      let mul = 0.6;   // 乘性步长：×(1+mul) / ÷(1+mul)——初值 (F, perToken) 拆分可与
      for (let round = 0; round < 32; round++) {   // 真值差数量级（TPOT 锚只定和），加性步长跨不过去
        let improved = false;
        for (const idx of (fitBeta ? [0, 1, 2, 3] : [0, 1, 2])) {
          const cur = [F, PD, PP, BETA];
          // 候选移动：加性 ±step（局部精调）+ 乘性（数量级逃生；β 是 O(0.1) 量级指数，只走加性）
          const moves = [cur[idx] + steps[idx], cur[idx] - steps[idx]];
          if (idx < 3) { moves.push(cur[idx] * (1 + mul), cur[idx] / (1 + mul)); }
          for (const v of moves) {
            const t = cur.slice(); t[idx] = Math.max(1e-9, v);
            const l = lossAt(t[0], t[1], t[2], fitBeta ? t[3] : BETA, cs, trim).loss;
            evals++;
            if (l < best - 1e-6) { best = l; [F, PD, PP, BETA] = t; improved = true; break; }
          }
        }
        for (let i = 0; i < 4; i++) steps[i] *= 0.88;
        mul *= 0.88;
        if (opts.onProgress) opts.onProgress({
          phase: label, round: round + 1, evals: evals, loss: best / 2,
          params: { F: F, pd: PD, ppRef: PP, beta: BETA },
        });
        await new Promise(r => setTimeout(r, 0));   // 让出主线程，UI 进度可刷新
        if (best / 2 < 0.03 || (!improved && round > 6)) break;
      }
      return { F: F, PD: PD, PP: PP, BETA: BETA, best: best, evals: evals };
    };

    // 第一遍全拟合。初值 (F, perToken) 拆分来自单工况标定，而这个拆分正是欠定自由度
    // （TPOT 锚只约束 F + P×batch 的和）——贪心下降可能落进错误盆地（如 F 主导而真值
    // perToken 主导），err 卡在 20-30%。自适应重启：err > 10%/指标时换拆分比例再拟，
    // 常规路径（初值即正确，如真实 2k2k 三组数据）不多花时间。
    const pass1 = await coordFit(conds, 'pass1', null, true);
    let evals = pass1.evals;
    const RESTART_ERR = 0.10;   // 单指标平均误差 10%
    const PD0 = cal.perTokenDec != null ? cal.perTokenDec : cal.perToken;
    const PP0 = cal.perTokenPre != null ? cal.perTokenPre : cal.perToken;
    const alts = [
      { F: Math.max(1e-3, cal.fixed * 0.05), PD: PD0 * 20, PP: PP0 * 20, BETA: 0.13 },   // perToken 主导
      { F: Math.max(1e-3, cal.fixed * 0.2), PD: PD0 * 4, PP: PP0 * 4, BETA: 0.3 },       // 折中 + 高 β
    ];
    for (const alt of alts) {
      if (pass1.best / 2 <= RESTART_ERR) break;
      const r = await coordFit(conds, 'pass1-alt', alt, true);
      evals += r.evals;
      if (r.best < pass1.best) {
        pass1.F = r.F; pass1.PD = r.PD; pass1.PP = r.PP; pass1.BETA = r.BETA;
        pass1.best = r.best;
      }
    }
    const det1 = lossAt(pass1.F, pass1.PD, pass1.PP, pass1.BETA, conds, false).det;
    const kept = [], droppedRows = [];
    conds.forEach((c, i) => {
      // 基准工况（conditions[0]）不剔：它是用户当前 what-if 的锚点——拟合拟不上它时
      // 问题在拟合或导入一致性，静默扔掉锚点只会让报告失真
      if (i > 0 && det1[i].resid > 0.2) droppedRows.push(Object.assign({ dropped: true }, det1[i]));
      else kept.push(c);
    });
    // 保护：剔到不足 3 个工况就不再剔（拟合自由度保不住）
    let fit = pass1, det = det1;
    if (droppedRows.length && kept.length >= 3) {
      const pass2 = await coordFit(kept, 'pass2', null, false);
      evals += pass2.evals;
      fit = pass2;
      det = lossAt(pass2.F, pass2.PD, pass2.PP, pass2.BETA, kept, false).det;
    } else {
      droppedRows.length = 0;
      det = conds.map((c, i) => det1[i]);
    }
    // β 可辨识性按保留工况重算：识别工况（不同 mnbt）全被剔除时 β 只是 pass1 的
    // 外推值，如实报告不可辨识（UI 提示补测其它 mnbt）
    const mnbtKept = {};
    for (const c of kept) mnbtKept[Math.max(16, c.params.mnbt | 0)] = 1;
    const fitBetaKept = Object.keys(mnbtKept).length >= 2;

    const err = det.reduce((s, d) => s + d.resid, 0) / det.length / 2;   // 单指标平均误差
    const calOut = Object.assign({}, cal, {
      fixed: fit.F, perTokenDec: fit.PD, perToken: fit.PD, perTokenPre: fit.PP,
      ppRefMnbt: refMnbt, ppBeta: fit.BETA,
    });
    // 基准工况（conditions[0]）复现值——校准状态行展示
    const m0 = simWith(fit.F, fit.PD, fit.PP, fit.BETA, condsAll[0].params);
    calOut.speedCalib = {
      ttft: m0.ttftMean, tpot: m0.tpotMean, err: err * 2,
      ratio: fit.PP / Math.max(1e-12, fit.PD),
      joint: true, nConds: det.length, beta: fit.BETA, refMnbt: refMnbt,
    };
    // 汇总报告：保留工况（精拟残差）+ 剔除工况（第一遍残差）+ 结构性失败
    const report = {
      refMnbt: refMnbt, fitBeta: fitBetaKept,
      params: { F: fit.F, pd: fit.PD, ppRef: fit.PP, beta: fit.BETA },
      err: err, evals: evals, ms: Date.now() - t0,
      conds: det.concat(droppedRows).concat(failed.map(f => ({ tag: f.tag, simfail: true, reason: f.reason }))),
    };
    return { ok: true, cal: calOut, report: report };
  }

  return {
    calibrate: calibrate,
    simulate: simulate,
    calibrateSpeed: calibrateSpeed,
    calibrateJoint: calibrateJoint,
    ConcProfile: ConcProfile,
    quantile: quantile,
    rand01: rand01,
  };
});
