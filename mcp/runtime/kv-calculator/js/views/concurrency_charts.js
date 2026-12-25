/* concurrency_charts.js — 「最大并发预估」原生 SVG 可视化组件。
 *
 * 零外部依赖，沿用计算器 dataviz CSS 变量（适配浅/深双主题与 zeroMode）。
 * 组成：
 *   1. renderSummaryStrip        — 指标概览、P/D 并发对比与最大序列长度标尺
 *   2. renderPoolPackingChart    — 单卡 KV Cache Block 分配条形图
 *   3. renderRequestProfileChart — P 节点阶段柱状图 / D 节点生成占用曲线图
 *   4. renderLengthSweepChart    — 输入长度与最大并发趋势折线图
 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const GIB = 1024 * 1024 * 1024;

  function esc(s) { return F.escapeHtml(String(s == null ? "" : s)); }
  function attr(s) { return F.escapeAttr(String(s == null ? "" : s)); }
  function fmtInt(v) { return Math.round(Number(v) || 0).toLocaleString("en-US"); }
  function sf(v) {
    const n = Number(v);
    return Number.isFinite(n) ? Number(n.toFixed(1)) : 0;
  }

  /** 二进制 token 缩写（严格按 1k = 1024 换算，16384 = 16k）。 */
  function fmtShortTok(v) {
    const n = Math.max(0, Math.round(Number(v) || 0));
    if (n === 0) return "0";
    if (n >= 1024) {
      const k = n / 1024;
      const r1 = Math.round(k * 10) / 10;
      return `${Number.isInteger(r1) ? r1.toFixed(0) : r1.toFixed(1)}k`;
    }
    return fmtInt(n);
  }

  function resolveDisplayInputLen(ctx) {
    const actual = Math.max(0, Math.trunc(Number(ctx && ctx.inputLen) || 0));
    if (ctx && ctx.displayInputLen != null && Number.isFinite(Number(ctx.displayInputLen))) {
      return Math.max(0, Math.trunc(Number(ctx.displayInputLen)));
    }
    const tpl = Math.max(0, Math.trunc(Number(ctx && ctx.templateTokens) || 0));
    return (tpl > 0 && actual > tpl) ? (actual - tpl) : actual;
  }

  function fmtGiBFromBlocks(blocks, bpb) {
    const gb = ((Number(blocks) || 0) * (Number(bpb) || 0)) / GIB;
    return `${F.fmtNum(gb, 2)} GiB`;
  }

  function niceMax(val) {
    const v = Number(val) || 0;
    if (v <= 0) return 10;
    const exp = Math.pow(10, Math.floor(Math.log10(v)));
    const norm = v / exp;
    let step = 10;
    if (norm <= 1) step = 1;
    else if (norm <= 1.2) step = 1.2;
    else if (norm <= 1.5) step = 1.5;
    else if (norm <= 2) step = 2;
    else if (norm <= 2.5) step = 2.5;
    else if (norm <= 3) step = 3;
    else if (norm <= 4) step = 4;
    else if (norm <= 5) step = 5;
    else if (norm <= 6) step = 6;
    else if (norm <= 8) step = 8;
    return Math.max(1, Math.ceil(step * exp));
  }

  // ---------- 1. 指标概览 + P/D 并发对比 + 最大序列长度 ----------
  function renderSummaryStrip(ctx) {
    const { pd, activeTab, dp, inputLen, outputLen, zero } = ctx;
    const isP = activeTab !== "decode";
    const p = (!zero && pd && pd.prefill) ? pd.prefill : null;
    const d = (!zero && pd && pd.decode) ? pd.decode : null;
    const pTotal = p ? (Number(p.total_concurrency) || 0) : 0;
    const dTotal = d ? (Number(d.total_concurrency) || 0) : 0;
    const pRank = p ? (Number(p.blocks_fit_per_rank) || 0) : 0;
    const dRank = d ? (Number(d.blocks_fit_per_rank) || 0) : 0;
    const curTotal = isP ? pTotal : dTotal;
    const curRank = isP ? pRank : dRank;
    const curRole = isP ? "P 节点预估最大并发" : "D 节点预估最大并发";
    const dpNum = Math.max(1, Math.trunc(dp || 1));
    const accentVar = isP ? "var(--pie-kv)" : "var(--pie-act)";

    let ratioBadge = "";
    if (!zero) {
      if (pTotal === 0 && dTotal === 0) ratioBadge = "显存不足";
      else if (pTotal > 0 && dTotal === 0) ratioBadge = "D 节点为 0";
      else if (dTotal > 0 && pTotal === 0) ratioBadge = "P 节点为 0";
      else if (pTotal === dTotal) ratioBadge = "P = D";
      else if (pTotal > dTotal) ratioBadge = `P:D = ${(pTotal / dTotal).toFixed(1)}:1`;
      else ratioBadge = `P:D = 1:${(dTotal / pTotal).toFixed(1)}`;
    }
    const maxPD = Math.max(1, pTotal, dTotal);
    const pW = zero ? 0 : (pTotal > 0 ? Math.max(4, (pTotal / maxPD) * 100) : 0);
    const dW = zero ? 0 : (dTotal > 0 ? Math.max(4, (dTotal / maxPD) * 100) : 0);

    const smP = p && p.single_max_tokens != null ? Number(p.single_max_tokens) || 0 : 0;
    const smD = d && d.single_max_tokens != null ? Number(d.single_max_tokens) || 0 : 0;
    const curSm = zero ? 0 : (isP ? smP : smD);
    const dispIn = zero ? 0 : resolveDisplayInputLen(ctx);
    const curWork = zero ? 0 : (isP ? Math.max(0, dispIn) : Math.max(0, dispIn + (Number(outputLen) || 0)));
    const smPct = (!zero && curSm > 0) ? Math.min(100, Math.max(curWork > 0 ? 3 : 0, (curWork / curSm) * 100)) : 0;
    const smOver = !zero && curSm > 0 && curWork > curSm;
    const smSub = (!zero && curSm > 0) ? `${fmtShortTok(curWork)} / ${fmtShortTok(curSm)}` : "";

    return `<div class="conc-hero-strip">` +
      `<div class="conc-hero-card is-primary" style="--conc-accent:${accentVar}">` +
      `  <div class="ch-eyebrow">${esc(curRole)}</div>` +
      `  <div class="ch-value">${fmtInt(curTotal)}<span> 个</span></div>` +
      `  <div class="ch-sub">单卡 ${fmtInt(curRank)}${dpNum > 1 ? ` × DP ${dpNum}` : ""}</div>` +
      `</div>` +
      `<div class="conc-hero-card">` +
      `  <div class="ch-head-row"><span class="ch-eyebrow">P / D 并发对比</span>` +
      (ratioBadge ? `<span class="ch-pill">${esc(ratioBadge)}</span>` : "") + `</div>` +
      `  <div class="conc-pd-bars">` +
      `    <button type="button" class="conc-pd-bar-row${isP ? " is-active" : ""}" data-pd-tab="prefill">` +
      `      <span class="cpb-lbl">P 节点</span>` +
      `      <span class="cpb-track"><span class="cpb-fill is-p" style="width:${sf(pW)}%"></span></span>` +
      `      <span class="cpb-val">${fmtInt(pTotal)}</span>` +
      `    </button>` +
      `    <button type="button" class="conc-pd-bar-row${!isP ? " is-active" : ""}" data-pd-tab="decode">` +
      `      <span class="cpb-lbl">D 节点</span>` +
      `      <span class="cpb-track"><span class="cpb-fill is-d" style="width:${sf(dW)}%"></span></span>` +
      `      <span class="cpb-val">${fmtInt(dTotal)}</span>` +
      `    </button>` +
      `  </div>` +
      `</div>` +
      `<div class="conc-hero-card">` +
      `  <div class="ch-eyebrow">${isP ? "P 节点最大序列长度" : "D 节点最大序列长度"}</div>` +
      `  <div class="ch-value is-sm">${fmtInt(curSm)}<span> tokens</span></div>` +
      `  <div class="conc-len-bar"><span class="clb-fill${smOver ? " is-over" : ""}" style="width:${sf(smPct)}%"></span></div>` +
      (smSub ? `  <div class="ch-sub">${esc(smSub)}</div>` : "") +
      `</div>` +
      `</div>`;
  }

  // ---------- 2. 单卡 KV Cache Block 分配 ----------
  function renderPoolPackingChart(ctx) {
    const { pd, activeTab, nb, usableNb, bpb, zero } = ctx;
    const isP = activeTab !== "decode";
    const p = (!zero && pd && pd.prefill) ? pd.prefill : null;
    const d = (!zero && pd && pd.decode) ? pd.decode : null;
    const fitRank = zero ? 0 : (isP ? (p ? p.blocks_fit_per_rank : 0) : (d ? d.blocks_fit_per_rank : 0));
    const admVal = zero ? 0 : (isP ? (p ? p.admission_required_blocks : 0) : (d ? d.remote_adm_blocks : 0));
    const heldVal = zero ? 0 : (isP ? (p ? p.resident_held_blocks : 0) : (d ? d.peak_held_blocks : 0));

    const W = 680, bx = 12, bw = 656, by = 18, bh = 32;
    let svgBody = "";
    let legendHtml = "";

    if (zero || nb <= 0) {
      svgBody = `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" fill="var(--pie-rest)" />` +
        `<text x="${W / 2}" y="${by + bh / 2 + 4}" text-anchor="middle" class="csvg-inner-lbl is-muted">0 block</text>`;
      legendHtml = `<div class="conc-chart-legend"><span><i style="background:var(--pie-rest)"></i>可用block</span></div>`;
    } else if (fitRank <= 0) {
      const needBlk = Math.max(1, admVal, heldVal);
      const scaleMax = Math.max(nb, needBlk);
      const availW = Math.max(4, (usableNb / scaleMax) * bw);
      const reqW = Math.max(4, (needBlk / scaleMax) * bw);
      svgBody =
        `<rect x="${bx}" y="${by - 4}" width="${sf(reqW)}" height="16" rx="4" fill="var(--danger-soft)" stroke="var(--danger)" stroke-width="1">` +
        `  <title>单请求需求：${fmtInt(needBlk)} block（${fmtGiBFromBlocks(needBlk, bpb)}）</title></rect>` +
        `<text x="${bx + 6}" y="${by + 7}" class="csvg-mini-lbl is-danger">需求 ${fmtInt(needBlk)} block</text>` +
        `<rect x="${bx}" y="${by + 16}" width="${sf(availW)}" height="16" rx="4" fill="var(--pie-kv)" opacity="0.85">` +
        `  <title>单卡可用：${fmtInt(usableNb)} block（${fmtGiBFromBlocks(usableNb, bpb)}）</title></rect>` +
        `<text x="${bx + 6}" y="${by + 27}" class="csvg-mini-lbl">可用 ${fmtInt(usableNb)} block</text>`;
      legendHtml = `<div class="conc-chart-legend">` +
        `<span class="is-danger"><i style="background:var(--danger)"></i>单请求需求block</span>` +
        `<span><i style="background:var(--pie-kv)"></i>单卡可用block</span>` +
        `</div>`;
    } else {
      const resCount = Math.max(0, fitRank - 1);
      const resBlocks = resCount * heldVal;
      const lastBlocks = Math.min(Math.max(0, usableNb - resBlocks), Math.max(admVal, heldVal));
      const remBlocks = Math.max(0, usableNb - resBlocks - lastBlocks);
      const nullBlocks = Math.max(0, nb - usableNb);

      const x0 = bx;
      const wRes = (resBlocks / nb) * bw;
      const wLast = (lastBlocks / nb) * bw;
      const wRem = (remBlocks / nb) * bw;
      const wNull = Math.max(nullBlocks > 0 ? 2 : 0, (nullBlocks / nb) * bw);

      const xRes = x0;
      const xLast = xRes + wRes;
      const xRem = xLast + wLast;
      const xNull = Math.min(bx + bw - wNull, xRem + wRem);

      const parts = [];
      parts.push(`<defs><clipPath id="csvg-pack-clip"><rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" /></clipPath></defs>`);
      parts.push(`<g clip-path="url(#csvg-pack-clip)">`);
      parts.push(`<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="var(--pie-rest)" />`);

      if (wRes > 0.5) {
        const resPct = ((resBlocks / nb) * 100).toFixed(1);
        parts.push(
          `<rect x="${sf(xRes)}" y="${by}" width="${sf(wRes)}" height="${bh}" fill="var(--pie-kv)">` +
          `<title>常驻block（${fmtInt(resCount)} × ${fmtInt(heldVal)}）：${fmtInt(resBlocks)} block · ${fmtGiBFromBlocks(resBlocks, bpb)} (${resPct}%)</title></rect>`
        );
        if (resCount > 1 && wRes >= 28) {
          const tickDivs = Math.min(resCount, 24);
          let ticks = "";
          for (let i = 1; i < tickDivs; i++) {
            const tx = xRes + (wRes * i) / tickDivs;
            ticks += `<line x1="${sf(tx)}" y1="${by + 3}" x2="${sf(tx)}" y2="${by + bh - 3}" stroke="var(--surface)" stroke-opacity="0.35" stroke-width="1" />`;
          }
          parts.push(ticks);
        }
        if (wRes >= 86) {
          parts.push(`<text x="${sf(xRes + wRes / 2)}" y="${by + bh / 2 + 4}" text-anchor="middle" class="csvg-inner-lbl">${fmtInt(resBlocks)} block</text>`);
        }
      }
      if (wLast > 0.5) {
        const lastPct = ((lastBlocks / nb) * 100).toFixed(1);
        parts.push(
          `<rect x="${sf(xLast)}" y="${by}" width="${sf(wLast)}" height="${bh}" fill="var(--pie-weight)">` +
          `<title>${attr(`准入预留block：${fmtInt(lastBlocks)} block · ${fmtGiBFromBlocks(lastBlocks, bpb)} (${lastPct}%)`)}</title></rect>`
        );
        if (wLast >= 68) {
          parts.push(`<text x="${sf(xLast + wLast / 2)}" y="${by + bh / 2 + 4}" text-anchor="middle" class="csvg-inner-lbl">${fmtInt(lastBlocks)} block</text>`);
        }
      }
      if (wRem > 0.5) {
        const remPct = ((remBlocks / nb) * 100).toFixed(1);
        parts.push(
          `<rect x="${sf(xRem)}" y="${by}" width="${sf(wRem)}" height="${bh}" fill="var(--pie-rest)">` +
          `<title>剩余block：${fmtInt(remBlocks)} block · ${fmtGiBFromBlocks(remBlocks, bpb)} (${remPct}%)</title></rect>`
        );
        if (wRem >= 64) {
          parts.push(`<text x="${sf(xRem + wRem / 2)}" y="${by + bh / 2 + 4}" text-anchor="middle" class="csvg-inner-lbl is-muted">${fmtInt(remBlocks)}</text>`);
        }
      }
      if (nullBlocks > 0) {
        parts.push(
          `<rect x="${sf(xNull)}" y="${by}" width="${sf(wNull)}" height="${bh}" fill="var(--text-faint)" opacity="0.7">` +
          `<title>系统保留block：${fmtInt(nullBlocks)} block</title></rect>`
        );
      }
      parts.push(`</g>`);
      parts.push(`<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" fill="none" stroke="var(--border)" stroke-width="1" />`);
      svgBody = parts.join("");

      legendHtml = `<div class="conc-chart-legend">` +
        `<span><i style="background:var(--pie-kv)"></i>常驻block</span>` +
        `<span><i style="background:var(--pie-weight)"></i>准入预留block</span>` +
        `<span><i style="background:var(--pie-rest)"></i>剩余block</span>` +
        `<span><i style="background:var(--text-faint)"></i>系统保留block</span>` +
        `</div>`;
    }

    return `<div class="conc-chart-card">` +
      `<div class="conc-chart-head">` +
      `  <div class="conc-chart-title">单卡 KV Cache Block 分配</div>` +
      `</div>` +
      `<svg id="conc-packing-svg" viewBox="0 0 ${W} 68" class="conc-chart-svg" role="img" aria-label="单卡 KV Cache Block 分配">${svgBody}</svg>` +
      legendHtml +
      `</div>`;
  }

  // ---------- 3. 单请求 KV 占用（P 阶段柱状图 / D 生成曲线图） ----------
  function renderPrefillBarsChart(ctx) {
    const { pd, zero } = ctx;
    const p = (!zero && pd && pd.prefill) ? pd.prefill : null;
    const chk1 = p ? (Number(p.check1_blocks) || 0) : 0;
    const chk2 = p ? (Number(p.check2_blocks) || 0) : 0;
    const mChunk = p ? (Number(p.multi_chunk_peak_blocks) || 0) : 0;
    const pAdm = p ? (Number(p.admission_required_blocks) || 0) : 0;
    const pHeld = p ? (Number(p.resident_held_blocks) || 0) : 0;
    const rd = (p && p.resident_detail) ? p.resident_detail : { full_blocks: pHeld, swa_blocks: 0, state_blocks: 0, overhead_blocks: 0 };

    const W = 420, H = 205;
    const padL = 52, padR = 14, padT = 24, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const yMax = niceMax(Math.max(chk1, chk2, mChunk, pHeld, 1));
    const yOf = (v) => padT + plotH * (1 - Math.min(yMax, Math.max(0, v)) / yMax);

    let grid = "";
    for (let i = 0; i <= 3; i++) {
      const val = Math.round((yMax * i) / 3);
      const y = yOf(val);
      grid += `<line x1="${padL}" y1="${sf(y)}" x2="${W - padR}" y2="${sf(y)}" stroke="var(--gridline)" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${padL - 6}" y="${sf(y + 3)}" text-anchor="end" class="csvg-axis">${fmtInt(val)}</text>`;
    }

    const bars = [
      { label: "全序列准入", val: chk1, isAdm: !zero && pAdm > 0 && chk1 === pAdm, kind: "adm" },
      { label: "首块分配", val: chk2, isAdm: !zero && pAdm > 0 && chk2 === pAdm, kind: "adm" },
      { label: "分块峰值", val: mChunk, isAdm: !zero && pAdm > 0 && mChunk === pAdm, kind: "adm" },
      { label: "常驻block", val: pHeld, isAdm: false, kind: "res" },
    ];
    const barW = 46;
    const stepX = plotW / bars.length;
    let barsSvg = "";
    let admMarked = false;
    bars.forEach((b, idx) => {
      const cx = padL + stepX * (idx + 0.5);
      const bx = cx - barW / 2;
      const topY = yOf(b.val);
      const bh = Math.max(b.val > 0 ? 2 : 0, padT + plotH - topY);
      if (b.kind === "res" && pHeld > 0 && (rd.swa_blocks > 0 || rd.state_blocks > 0 || rd.overhead_blocks > 0)) {
        const segs = [
          { label: "全量block", v: Number(rd.full_blocks) || 0, c: "var(--pie-kv)" },
          { label: "滑窗block", v: Number(rd.swa_blocks) || 0, c: "var(--pie-act)" },
          { label: "状态block", v: Number(rd.state_blocks) || 0, c: "var(--pie-os)" },
          { label: "线性状态block", v: Number(rd.overhead_blocks) || 0, c: "var(--pie-nontorch)" },
        ].filter((s) => s.v > 0);
        let curBottom = padT + plotH;
        const totSeg = segs.reduce((a, s) => a + s.v, 0) || pHeld;
        segs.forEach((s) => {
          const sh = (s.v / totSeg) * bh;
          const sy = curBottom - sh;
          barsSvg += `<rect x="${sf(bx)}" y="${sf(sy)}" width="${barW}" height="${sf(Math.max(1, sh))}" fill="${s.c}">` +
            `<title>${b.label} · ${s.label}：${fmtInt(s.v)} block</title></rect>`;
          curBottom = sy;
        });
      } else {
        let fill = "var(--seq-3)";
        if (b.kind === "res") fill = "var(--pie-kv)";
        else if (b.isAdm) fill = "var(--pie-weight)";
        barsSvg += `<rect x="${sf(bx)}" y="${sf(topY)}" width="${barW}" height="${sf(bh)}" rx="4" fill="${fill}">` +
          `<title>${b.label}：${fmtInt(b.val)} block</title></rect>`;
      }
      barsSvg += `<text x="${sf(cx)}" y="${sf(topY - 5)}" text-anchor="middle" class="csvg-val">${fmtInt(b.val)}</text>`;
      if (b.isAdm && !admMarked) {
        admMarked = true;
        barsSvg += `<text x="${sf(cx)}" y="${sf(Math.max(11, topY - 16))}" text-anchor="middle" class="csvg-badge">准入峰值</text>`;
      }
      barsSvg += `<text x="${sf(cx)}" y="${H - 12}" text-anchor="middle" class="csvg-axis">${esc(b.label)}</text>`;
    });

    const legend = `<div class="conc-chart-legend">` +
      `<span><i style="background:var(--pie-weight)"></i>准入峰值</span>` +
      `<span><i style="background:var(--pie-kv)"></i>常驻block</span>` +
      (rd.swa_blocks > 0 ? `<span><i style="background:var(--pie-act)"></i>滑窗block</span>` : "") +
      (rd.state_blocks > 0 ? `<span><i style="background:var(--pie-os)"></i>状态block</span>` : "") +
      (rd.overhead_blocks > 0 ? `<span><i style="background:var(--pie-nontorch)"></i>线性状态block</span>` : "") +
      `</div>`;

    return `<div class="conc-chart-card">` +
      `<div class="conc-chart-head">` +
      `  <div class="conc-chart-title">P 节点单请求阶段占用（block）</div>` +
      `</div>` +
      `<svg id="conc-prefill-svg" viewBox="0 0 ${W} ${H}" class="conc-chart-svg" role="img" aria-label="P 节点单请求阶段占用柱状图">${grid}${barsSvg}</svg>` +
      legend +
      `</div>`;
  }

  function renderDecodeCurveChart(ctx) {
    const { pd, inputLen, outputLen, zero } = ctx;
    const d = (!zero && pd && pd.decode) ? pd.decode : null;
    const dAdm = d ? (Number(d.remote_adm_blocks) || 0) : 0;
    const dStart = d ? (Number(d.start_held_blocks) || 0) : 0;
    const dEnd = d ? (Number(d.end_held_blocks) || 0) : 0;
    const dPeak = d ? (Number(d.peak_held_blocks) || 0) : 0;
    const peakCtx = d ? (Number(d.peak_context_len) || 0) : 0;
    const sawDelta = d ? (Number(d.sawtooth_delta) || 0) : 0;
    const startCtx = Math.max(1, Math.trunc(Number(inputLen) || 0));
    const endCtx = startCtx + Math.max(0, Math.trunc(Number(outputLen) || 0));
    const dispIn = resolveDisplayInputLen(ctx);
    const tplShift = (dispIn > 0 && startCtx > dispIn) ? (startCtx - dispIn) : 0;
    const dispStart = Math.max(1, startCtx - tplShift);
    const dispEnd = Math.max(dispStart, endCtx - tplShift);

    let curve = (d && Array.isArray(d.lifetime_curve) && d.lifetime_curve.length)
      ? d.lifetime_curve
      : (zero ? [] : [{ ctx: startCtx, held: dStart, is_peak: dStart === dPeak }, { ctx: endCtx, held: dEnd, is_peak: dEnd === dPeak }]);

    const W = 420, H = 205;
    const padL = 52, padR = 18, padT = 24, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxCurveY = curve.reduce((a, pt) => Math.max(a, Number(pt.held) || 0), 0);
    const yMax = niceMax(Math.max(dAdm, dPeak, maxCurveY, 1));
    const xSpan = Math.max(1, endCtx - startCtx);
    const xOf = (c) => padL + (endCtx === startCtx ? plotW * 0.5 : ((Math.min(endCtx, Math.max(startCtx, c)) - startCtx) / xSpan) * plotW);
    const yOf = (v) => padT + plotH * (1 - Math.min(yMax, Math.max(0, v)) / yMax);

    let grid = "";
    for (let i = 0; i <= 3; i++) {
      const val = Math.round((yMax * i) / 3);
      const y = yOf(val);
      grid += `<line x1="${padL}" y1="${sf(y)}" x2="${W - padR}" y2="${sf(y)}" stroke="var(--gridline)" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${padL - 6}" y="${sf(y + 3)}" text-anchor="end" class="csvg-axis">${fmtInt(val)}</text>`;
    }

    let body = "";
    if (curve.length >= 2) {
      const pts = curve.map((pt) => `${sf(xOf(pt.ctx))},${sf(yOf(pt.held))}`).join(" ");
      const areaPts = `${sf(xOf(curve[0].ctx))},${sf(yOf(0))} ${pts} ${sf(xOf(curve[curve.length - 1].ctx))},${sf(yOf(0))}`;
      body += `<polygon points="${areaPts}" fill="var(--pie-act)" fill-opacity="0.14" />`;
      body += `<polyline points="${pts}" fill="none" stroke="var(--pie-act)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />`;
    } else if (curve.length === 1) {
      const x0 = padL, x1 = W - padR, y = yOf(curve[0].held);
      body += `<line x1="${x0}" y1="${sf(y)}" x2="${x1}" y2="${sf(y)}" stroke="var(--pie-act)" stroke-width="2.2" />`;
    }

    if (!zero && dAdm > 0) {
      const ay = yOf(dAdm);
      body += `<circle cx="${sf(padL)}" cy="${sf(ay)}" r="3.5" fill="var(--pie-kv)" stroke="var(--surface)" stroke-width="1.2">` +
        `<title>远端准入占用：${fmtInt(dAdm)} block</title></circle>`;
      body += `<text x="${sf(padL + 6)}" y="${sf(Math.min(padT + plotH - 4, ay + 12))}" class="csvg-mini-lbl is-kv">${fmtInt(dAdm)}</text>`;
    }
    if (!zero && dPeak > 0) {
      const px = xOf(peakCtx || endCtx);
      const py = yOf(dPeak);
      if (sawDelta > 0) {
        body += `<line x1="${padL}" y1="${sf(py)}" x2="${W - padR}" y2="${sf(py)}" stroke="var(--pie-weight)" stroke-width="1" stroke-dasharray="4 3" />`;
      }
      body += `<circle cx="${sf(px)}" cy="${sf(py)}" r="4.5" fill="var(--pie-weight)" stroke="var(--surface)" stroke-width="1.5">` +
        `<title>峰值占用：${fmtInt(dPeak)} block (@ ${fmtInt(Math.max(1, (peakCtx || endCtx) - tplShift))} tokens)</title></circle>`;
      const anchor = px > W - 95 ? "end" : (px < padL + 50 ? "start" : "middle");
      body += `<text x="${sf(px)}" y="${sf(Math.max(12, py - 8))}" text-anchor="${anchor}" class="csvg-badge">峰值 ${fmtInt(dPeak)}</text>`;
      if (endCtx > startCtx) {
        const ex = xOf(endCtx), ey = yOf(dEnd);
        if (Math.abs(ex - px) > 8 || Math.abs(ey - py) > 6) {
          body += `<circle cx="${sf(ex)}" cy="${sf(ey)}" r="3.5" fill="var(--pie-act)" stroke="var(--surface)" stroke-width="1.2">` +
            `<title>终态占用：${fmtInt(dEnd)} block</title></circle>`;
        }
      }
    }

    if (endCtx > startCtx) {
      const midCtx = Math.round((dispStart + dispEnd) / 2);
      body += `<text x="${padL}" y="${H - 12}" text-anchor="start" class="csvg-axis">${fmtShortTok(dispStart)}</text>`;
      body += `<text x="${sf(padL + plotW / 2)}" y="${H - 12}" text-anchor="middle" class="csvg-axis">${fmtShortTok(midCtx)}</text>`;
      body += `<text x="${W - padR}" y="${H - 12}" text-anchor="end" class="csvg-axis">${fmtShortTok(dispEnd)}</text>`;
    } else {
      body += `<text x="${sf(padL + plotW / 2)}" y="${H - 12}" text-anchor="middle" class="csvg-axis">${fmtShortTok(dispStart)}</text>`;
    }

    const legend = `<div class="conc-chart-legend">` +
      `<span><i style="background:var(--pie-act)"></i>生成阶段占用</span>` +
      `<span><i style="background:var(--pie-weight)"></i>峰值占用</span>` +
      `<span><i style="background:var(--pie-kv)"></i>远端准入占用</span>` +
      `</div>`;

    return `<div class="conc-chart-card">` +
      `<div class="conc-chart-head">` +
      `  <div class="conc-chart-title">D 节点单请求生成占用（block）</div>` +
      `</div>` +
      `<svg id="conc-decode-svg" viewBox="0 0 ${W} ${H}" class="conc-chart-svg" role="img" aria-label="D 节点单请求生成占用曲线">${grid}${body}</svg>` +
      legend +
      `</div>`;
  }

  function renderRequestProfileChart(ctx) {
    return ctx.activeTab === "decode" ? renderDecodeCurveChart(ctx) : renderPrefillBarsChart(ctx);
  }

  // ---------- 4. 输入长度与最大并发趋势 ----------
  function renderLengthSweepChart(ctx) {
    const { pd, activeTab, zero } = ctx;
    const isP = activeTab !== "decode";
    const rawSweep = (!zero && pd && Array.isArray(pd.length_sweep)) ? pd.length_sweep : [];
    const actualIn = Math.max(0, Math.trunc(Number(ctx.inputLen) || 0));
    const dispIn = resolveDisplayInputLen(ctx);
    const stripTpl = !zero && dispIn > 0 && actualIn > dispIn;
    let sweep = rawSweep.map((pt) => ({
      ...pt,
      display_len: (stripTpl && pt.is_current) ? dispIn : pt.input_len,
    }));
    if (stripTpl && sweep.some((pt) => pt.is_current)) {
      sweep = sweep
        .filter((pt) => pt.is_current || pt.input_len !== dispIn)
        .sort((a, b) => a.display_len - b.display_len);
    }

    const W = 420, H = 205;
    const padL = 52, padR = 16, padT = 24, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = sweep.reduce((a, pt) => Math.max(a, Number(pt.prefill_total) || 0, Number(pt.decode_total) || 0), 0);
    const yMax = niceMax(Math.max(maxY, 1));
    const n = sweep.length;
    const xOfIdx = (i) => (n <= 1 ? padL + plotW * 0.5 : padL + (plotW * i) / (n - 1));
    const yOf = (v) => padT + plotH * (1 - Math.min(yMax, Math.max(0, v)) / yMax);

    let grid = "";
    for (let i = 0; i <= 3; i++) {
      const val = Math.round((yMax * i) / 3);
      const y = yOf(val);
      grid += `<line x1="${padL}" y1="${sf(y)}" x2="${W - padR}" y2="${sf(y)}" stroke="var(--gridline)" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${padL - 6}" y="${sf(y + 3)}" text-anchor="end" class="csvg-axis">${fmtInt(val)}</text>`;
    }

    let body = "";
    if (n > 0) {
      const curIdx = sweep.findIndex((pt) => pt.is_current);
      if (curIdx >= 0) {
        const cx = xOfIdx(curIdx);
        body += `<line x1="${sf(cx)}" y1="${padT}" x2="${sf(cx)}" y2="${padT + plotH}" stroke="var(--text-faint)" stroke-width="1" stroke-dasharray="3 3" />`;
      }
      if (n >= 2) {
        const pLine = sweep.map((pt, i) => `${sf(xOfIdx(i))},${sf(yOf(pt.prefill_total))}`).join(" ");
        const dLine = sweep.map((pt, i) => `${sf(xOfIdx(i))},${sf(yOf(pt.decode_total))}`).join(" ");
        if (isP) {
          body += `<polyline points="${dLine}" fill="none" stroke="var(--pie-act)" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.72" />`;
          body += `<polyline points="${pLine}" fill="none" stroke="var(--pie-kv)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />`;
        } else {
          body += `<polyline points="${pLine}" fill="none" stroke="var(--pie-kv)" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.72" />`;
          body += `<polyline points="${dLine}" fill="none" stroke="var(--pie-act)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />`;
        }
      }
      sweep.forEach((pt, i) => {
        const x = xOfIdx(i);
        const yp = yOf(pt.prefill_total);
        const yd = yOf(pt.decode_total);
        const rAct = pt.is_current ? 4.5 : 2.6;
        const rRef = pt.is_current ? 3.5 : 2.2;
        const tip = `${fmtShortTok(pt.display_len)}：P ${fmtInt(pt.prefill_total)} / D ${fmtInt(pt.decode_total)}`;
        if (isP) {
          body += `<circle cx="${sf(x)}" cy="${sf(yd)}" r="${rRef}" fill="var(--pie-act)" opacity="${pt.is_current ? 0.9 : 0.65}"><title>${tip}</title></circle>`;
          body += `<circle cx="${sf(x)}" cy="${sf(yp)}" r="${rAct}" fill="var(--pie-kv)" stroke="var(--surface)" stroke-width="${pt.is_current ? 1.5 : 1}"><title>${tip}</title></circle>`;
        } else {
          body += `<circle cx="${sf(x)}" cy="${sf(yp)}" r="${rRef}" fill="var(--pie-kv)" opacity="${pt.is_current ? 0.9 : 0.65}"><title>${tip}</title></circle>`;
          body += `<circle cx="${sf(x)}" cy="${sf(yd)}" r="${rAct}" fill="var(--pie-act)" stroke="var(--surface)" stroke-width="${pt.is_current ? 1.5 : 1}"><title>${tip}</title></circle>`;
        }
        if (pt.is_current) {
          const yCur = isP ? yp : yd;
          const vCur = isP ? pt.prefill_total : pt.decode_total;
          const anchor = x > W - 70 ? "end" : (x < padL + 45 ? "start" : "middle");
          body += `<text x="${sf(x)}" y="${sf(Math.max(12, yCur - 8))}" text-anchor="${anchor}" class="csvg-val">${fmtInt(vCur)}</text>`;
        }
      });

      const tickIdxs = new Set([0, n - 1]);
      if (n >= 5) tickIdxs.add(Math.floor((n - 1) / 2));
      if (n >= 7) { tickIdxs.add(Math.floor((n - 1) / 4)); tickIdxs.add(Math.floor(((n - 1) * 3) / 4)); }
      Array.from(tickIdxs).sort((a, b) => a - b).forEach((idx) => {
        const x = xOfIdx(idx);
        const anchor = idx === 0 ? "start" : (idx === n - 1 ? "end" : "middle");
        body += `<text x="${sf(x)}" y="${H - 12}" text-anchor="${anchor}" class="csvg-axis">${esc(fmtShortTok(sweep[idx].display_len))}</text>`;
      });
    } else {
      body += `<text x="${sf(padL + plotW / 2)}" y="${sf(padT + plotH / 2)}" text-anchor="middle" class="csvg-axis">0</text>`;
    }

    const legend = `<div class="conc-chart-legend">` +
      `<span><i style="background:var(--pie-kv)"></i>P 节点并发</span>` +
      `<span><i style="background:var(--pie-act)"></i>D 节点并发</span>` +
      `</div>`;

    return `<div class="conc-chart-card">` +
      `<div class="conc-chart-head">` +
      `  <div class="conc-chart-title">输入长度与最大并发趋势</div>` +
      `</div>` +
      `<svg id="conc-sweep-svg" viewBox="0 0 ${W} ${H}" class="conc-chart-svg" role="img" aria-label="输入长度与最大并发趋势">${grid}${body}</svg>` +
      legend +
      `</div>`;
  }

  function render(ctx) {
    const c = ctx || {};
    return `<div class="conc-viz">` +
      renderSummaryStrip(c) +
      renderPoolPackingChart(c) +
      `<div class="conc-chart-grid">` +
      renderRequestProfileChart(c) +
      renderLengthSweepChart(c) +
      `</div>` +
      `</div>`;
  }

  KVC.concurrencyCharts = {
    render,
    fmtShortTok,
    renderSummaryStrip,
    renderPoolPackingChart,
    renderRequestProfileChart,
    renderLengthSweepChart,
  };
})(globalThis);
