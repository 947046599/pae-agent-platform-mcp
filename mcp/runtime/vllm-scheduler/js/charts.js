// charts.js — Canvas 图表组件（无外部依赖，file:// 离线可用）
// 图表：
//  1. Gantt（请求时间线：等待灰 / prefill 红 / decode 蓝，抢占深红标记；缩放平移 + hover）
//  2. 并发曲线（仿真 running/prefill 中 + 在途 + 观测对比）
//  3. 每步 token 构成（堆叠面积 + 预算线）
//  4. KV 使用率（+ 抢占标记）
//  5. 直方图（TTFT / TPOT 分布 + 观测叠加）
(function (root, factory) {
  if (typeof module !== 'undefined' && module.exports) module.exports = factory();
  else root.VPC = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const C = {
    wait: '#c8ccd4', prefill: '#e15759', decode: '#4e79a7', preempt: '#a02c2e',
    obs: '#2e7d32', base: '#9e9e9e', grid: '#e8eaed', axis: '#6b7075', text: '#3c4043',
    accent: '#c2410c',
  };
  const FONT = '11px system-ui, "Microsoft YaHei", sans-serif';

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr; canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function niceTicks(min, max, n) {
    if (!(max > min)) return [min];
    const span = max - min;
    const step0 = span / n;
    const mag = Math.pow(10, Math.floor(Math.log(step0) / Math.LN10));
    let step = mag;
    for (const m of [1, 2, 2.5, 5, 10]) if (step0 <= m * mag) { step = m * mag; break; }
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(v);
    return out;
  }
  function fmtT(s) {
    if (s >= 3600) return (s / 3600).toFixed(1) + 'h';
    if (s >= 60) return (s / 60).toFixed(1) + 'm';
    if (s >= 10) return s.toFixed(0) + 's';
    return s.toFixed(1) + 's';
  }
  // 并发图横轴：统一秒（不用分/时）
  function fmtSec(s) {
    if (s >= 100) return Math.round(s).toLocaleString('zh-CN') + 's';
    if (s >= 10) return s.toFixed(0) + 's';
    return s.toFixed(1) + 's';
  }

  // ============ 1. Gantt（请求时间线）===========
  // 渲染在 app.js 中实现（direct 每请求一行 / agg 逐像素聚合双模式 + 交互）

  // ============ 2. 并发曲线 ============
  function drawConc(canvas, series, tMax) {
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 46, padR = 86, padT = 8, padB = 20;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    let yMax = 10;
    for (const s of series) for (const p of s.pts) if (p[1] > yMax) yMax = p[1];
    yMax *= 1.08;
    const t2x = t => padL + t / tMax * plotW;
    const y2y = v => padT + plotH - v / yMax * plotH;

    ctx.fillStyle = '#fff'; ctx.fillRect(padL, padT, plotW, plotH);
    ctx.font = FONT;
    ctx.strokeStyle = C.grid; ctx.fillStyle = C.axis;
    for (const tk of niceTicks(0, tMax, 6)) {
      const x = t2x(tk);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
      ctx.textAlign = 'center'; ctx.fillText(fmtSec(tk), x, h - 5);
    }
    for (const tk of niceTicks(0, yMax, 4)) {
      const y = y2y(tk);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(String(Math.round(tk)), padL - 5, y + 3);
    }
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.4;
      if (s.dash) ctx.setLineDash([4, 3]);
      ctx.globalAlpha = s.alpha == null ? 1 : s.alpha;
      ctx.beginPath();
      let started = false;
      for (const p of s.pts) {
        const x = t2x(p[0]), y = y2y(p[1]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1;
      if (s.label) {
        ctx.fillStyle = s.color; ctx.textAlign = 'left';
        ctx.fillText(s.label, padL + plotW + 4, y2y(s.labelY || s.pts[s.pts.length - 1][1]) + 3);
      }
    }
    ctx.strokeStyle = '#b6bace'; ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
  }

  // ============ 3. 每步 token 构成（堆叠） ============
  function drawTokens(canvas, steps, budget, tMax) {
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 46, padR = 44, padT = 8, padB = 20;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    let yMax = budget * 1.1;
    for (const s of steps) if (s.nTok > yMax) yMax = s.nTok;
    yMax = Math.ceil(yMax / 1024) * 1024;
    const t2x = t => padL + t / tMax * plotW;
    const y2y = v => padT + plotH - v / yMax * plotH;
    const sx = w => Math.max(1, plotW / steps.length * 0.9);

    ctx.fillStyle = '#fff'; ctx.fillRect(padL, padT, plotW, plotH);
    ctx.font = FONT;
    for (const tk of niceTicks(0, tMax, 6)) {
      const x = t2x(tk);
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'center'; ctx.fillText(fmtT(tk), x, h - 5);
    }
    for (const tk of niceTicks(0, yMax, 4)) {
      const y = y2y(tk);
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'right'; ctx.fillText(tk >= 1000 ? (tk / 1024).toFixed(0) + 'k' : String(tk), padL - 5, y + 3);
    }
    // 堆叠：prefill（下）+ decode（上）
    const bw = Math.max(0.5, plotW / steps.length * 0.8);
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      const x = t2x(s.t);
      if (x < padL - bw || x > padL + plotW) continue;
      const yPre = y2y(s.nPre), yTok = y2y(s.nTok);
      ctx.fillStyle = C.prefill; ctx.fillRect(x, yPre, bw, y2y(0) - yPre);
      ctx.fillStyle = C.decode; ctx.fillRect(x, yTok, bw, yPre - yTok);
    }
    // 预算线
    ctx.strokeStyle = C.accent; ctx.lineWidth = 1.4; ctx.setLineDash([6, 4]);
    ctx.beginPath(); ctx.moveTo(padL, y2y(budget)); ctx.lineTo(padL + plotW, y2y(budget)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = C.accent; ctx.textAlign = 'left';
    ctx.fillText('预算 ' + budget, padL + plotW + 4, y2y(budget) + 3);
    ctx.strokeStyle = '#b6bace'; ctx.lineWidth = 1; ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
  }

  // ============ 4. KV 使用率 ============
  function drawKv(canvas, steps, totalBlocks, tMax, preemptMarks) {
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 46, padR = 10, padT = 8, padB = 20;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const t2x = t => padL + t / tMax * plotW;
    const y2y = v => padT + plotH - v * plotH;   // v ∈ [0,1]

    ctx.fillStyle = '#fff'; ctx.fillRect(padL, padT, plotW, plotH);
    ctx.font = FONT;
    for (const tk of niceTicks(0, tMax, 6)) {
      const x = t2x(tk);
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'center'; ctx.fillText(fmtT(tk), x, h - 5);
    }
    for (const p of [0, 0.25, 0.5, 0.75, 1]) {
      const y = y2y(p);
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'right'; ctx.fillText(Math.round(p * 100) + '%', padL - 5, y + 3);
    }
    // 使用率曲线
    ctx.strokeStyle = '#7b5cb8'; ctx.lineWidth = 1.4;
    ctx.beginPath();
    let started = false;
    for (const s of steps) {
      const u = Math.max(0, Math.min(1, 1 - s.free / totalBlocks));
      const x = t2x(s.t), y = y2y(u);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // 抢占标记
    if (preemptMarks && preemptMarks.length) {
      ctx.fillStyle = C.preempt;
      for (const t of preemptMarks) {
        const x = t2x(t);
        if (x >= padL && x <= padL + plotW) ctx.fillRect(x - 0.5, padT, 1.4, 6);
      }
    }
    ctx.strokeStyle = '#b6bace'; ctx.lineWidth = 1; ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
  }

  // ============ 5. 直方图 ============
  // values: 当前仿真分布; obs: 观测分布（叠加）; opts: {bins, log, xLabel}
  function drawHist(canvas, values, obs, opts) {
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 40, padR = 10, padT = 8, padB = 26;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    opts = opts || {};
    const bins = opts.bins || 40;
    const all = values.concat(obs || []);
    if (!all.length) return;
    let lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
    if (opts.log) { lo = Math.max(1e-3, lo); hi = Math.max(hi, lo * 1.5); }
    if (!(hi > lo)) hi = lo + 1;
    const xf = opts.log ? (v => Math.log10(Math.max(1e-3, v))) : (v => v);
    const x0 = xf(lo), x1 = xf(hi);
    const t2x = v => padL + (xf(v) - x0) / (x1 - x0) * plotW;

    const cnt = new Array(bins).fill(0), cntO = new Array(bins).fill(0);
    for (const v of values) {
      let b = Math.floor((xf(v) - x0) / (x1 - x0) * bins);
      if (b >= 0 && b < bins) cnt[b]++;
    }
    if (obs) for (const v of obs) {
      let b = Math.floor((xf(v) - x0) / (x1 - x0) * bins);
      if (b >= 0 && b < bins) cntO[b]++;
    }
    let yMax = 1;
    for (const c of cnt) if (c > yMax) yMax = c;
    for (const c of cntO) if (c > yMax) yMax = c;
    const y2y = v => padT + plotH - v / yMax * plotH;

    ctx.fillStyle = '#fff'; ctx.fillRect(padL, padT, plotW, plotH);
    ctx.font = FONT;
    const bw = plotW / bins;
    // 观测（描边空心）
    if (obs) {
      ctx.strokeStyle = C.obs; ctx.lineWidth = 1.2;
      for (let b = 0; b < bins; b++) {
        if (!cntO[b]) continue;
        ctx.strokeRect(padL + b * bw + 0.5, y2y(cntO[b]), Math.max(1, bw - 1), y2y(0) - y2y(cntO[b]));
      }
    }
    // 仿真（实心）
    ctx.fillStyle = '#7ba7d4';
    for (let b = 0; b < bins; b++) {
      if (!cnt[b]) continue;
      ctx.fillRect(padL + b * bw + 0.5, y2y(cnt[b]), Math.max(1, bw - 1), y2y(0) - y2y(cnt[b]));
    }
    // 轴
    for (const tk of niceTicks(x0, x1, 5)) {
      const v = opts.log ? Math.pow(10, tk) : tk;
      const x = t2x(v);
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
      ctx.fillStyle = C.axis; ctx.textAlign = 'center';
      ctx.fillText(fmtT(v), x, h - 14);
    }
    ctx.fillStyle = C.axis; ctx.textAlign = 'center';
    ctx.fillText(opts.xLabel || '', padL + plotW / 2, h - 3);
    ctx.strokeStyle = '#b6bace'; ctx.lineWidth = 1; ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
  }

  return {
    colors: C,
    setup: setupCanvas,
    drawConc: drawConc,
    drawTokens: drawTokens,
    drawKv: drawKv,
    drawHist: drawHist,
    fmtT: fmtT,
    niceTicks: niceTicks,
  };
});
