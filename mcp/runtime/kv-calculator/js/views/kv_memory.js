/* kv_memory.js — KV Cache Memory 预估面板:显存构成环形图 + 瀑布式预算链(每卡)。
   口径单值:有日志且对齐=日志实测链;参数偏离=混合链(逐行标注 日志/预估/推算);
   无日志=名义预估链。环形图配色按 dataviz 调色板固定槽位(KV Cache Memory=slot1 蓝,
   与全工具语义一致;剩余=表面灰,去强调角色),片间 2px 表面色间隔,扇区带原生
   title 悬停;超预算时按各部分合计归一化并注明超支。
   hover 凸显:悬停扇区上浮(translateY + 投影,其余扇区退隐,CSS :hover/:has);图例行与扇区双向联动。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const { numOrNull: num } = KVC.util;

  function esc(s) { return F.escapeHtml(String(s)); }

  // 环形扇区 path(角度弧度,-π/2 起 = 12 点方向)
  function arcPath(cx, cy, rO, rI, a0, a1) {
    const p = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    const large = (a1 - a0) > Math.PI ? 1 : 0;
    const [x0, y0] = p(rO, a0), [x1, y1] = p(rO, a1);
    const [x2, y2] = p(rI, a1), [x3, y3] = p(rI, a0);
    return `M${x0.toFixed(2)},${y0.toFixed(2)} A${rO},${rO} 0 ${large} 1 ${x1.toFixed(2)},${y1.toFixed(2)}` +
      ` L${x2.toFixed(2)},${y2.toFixed(2)} A${rI},${rI} 0 ${large} 0 ${x3.toFixed(2)},${y3.toFixed(2)} Z`;
  }

  /** 扇区/图例 hover 双向联动:src 侧自身高亮由 CSS 承担,这里只点亮对方。 */
  function syncPair(donut, i, src, on) {
    donut.querySelectorAll('[data-i="' + i + '"]').forEach((n) => {
      const isSlice = n.classList.contains("donut-slice");
      if (isSlice && src !== "slice") n.classList.toggle("lifted", on);
      if (!isSlice && src !== "legend") n.classList.toggle("hover", on);
    });
  }

  function donutHtml(kv, c, zeroMode) {
    const consumers = [
      { label: "权重(每卡)", value: Number(c.weight_per_npu_gb) || 0, color: "var(--pie-weight)" },
      { label: "KV Cache Memory", value: Number(c.available_kv_gb) || 0, color: "var(--pie-kv)" },
      { label: "peak activation", value: Number(c.peak_activation_gb) || 0, color: "var(--pie-act)" },
      { label: "non-torch", value: Number(c.non_torch_gb) || 0, color: "var(--pie-nontorch)" },
      { label: "NPU graph memory", value: Number(c.npu_graph_gb) || 0, color: "var(--pie-os)" },
      { label: "OS 预留", value: Number(c.os_reserved_gb) || 0, color: "var(--pie-device-os, var(--seq-3))" },
    ];
    const sum = consumers.reduce((a, p) => a + p.value, 0);
    const rest = (kv.npu_hbm_gb || 0) - sum;
    const over = rest < -0.01;
    // 消费者按大小降序;「剩余未分配」仅当非超支且 >0.01(或加载中占位)时追加到末尾
    consumers.sort((a, b) => b.value - a.value);
    const parts = (!over && (rest > 0.01 || zeroMode))
      ? consumers.concat([{ label: "剩余未分配", value: Math.max(0, rest), color: "var(--pie-rest)" }])
      : consumers;
    const total = parts.reduce((a, p) => a + p.value, 0);   // 正常 = HBM;超支 = 各部分合计

    const cx = 105, cy = 100, rO = 88, rI = 55;
    let angle = -Math.PI / 2;
    let arcs = "";
    const legendRows = [];
    let idx = 0;
    for (const p of parts) {
      // 加载中:保留同一套图例(数值 0),不画扇区
      if (!zeroMode && p.value <= 0.001) continue;
      const frac = total > 0 ? p.value / total : 0;
      const a1 = angle + frac * 2 * Math.PI;
      if (!zeroMode) {
        arcs += `<path d="${arcPath(cx, cy, rO, rI, angle, a1)}" fill="${p.color}"` +
          ` stroke="var(--surface)" stroke-width="2" class="donut-slice" data-i="${idx}">` +
          `<title>${esc(p.label)}:${F.fmtGiB(p.value)}(${F.fmtNum(frac * 100, 1)}%)</title></path>`;
      }
      legendRows.push(
        `<div class="legend-item" data-i="${idx}"><span class="swatch" style="background:${p.color}"></span>` +
        `<span class="lg-name">${esc(p.label)}</span>` +
        `<span class="lg-val">${F.fmtGiB(p.value)}</span>` +
        `<span class="lg-pct">${F.fmtNum(frac * 100, 1)}%</span></div>`);
      angle = a1;
      idx++;
    }
    return `<div class="kv-donut">
      <svg viewBox="0 0 210 200" role="img" aria-label="每卡显存构成环形图" class="donut-svg">
        ${arcs}
        <text x="${cx}" y="${cy - 4}" text-anchor="middle" class="donut-center-val">${F.fmtNum(kv.npu_hbm_gb, 0)}</text>
        <text x="${cx}" y="${cy + 14}" text-anchor="middle" class="donut-center-lbl">GiB · 每卡 HBM</text>
      </svg>
      <div class="donut-legend">${legendRows.join("")}</div>
    </div>`;
  }

  /** 预算链公式块(正常/加载中复用同一结构,加载中各项为 0)。 */
  function budgetFormulaHtml(v) {
    // 各项 2 位小数；结果（KV Cache Memory）3 位小数，避免小值被舍入成 0/重复
    const g = (x) => `${F.fmtNum(x, 2)} GiB`;
    const gr = (x) => `${F.fmtNum(x, 3)} GiB`;
    const overNote = (v.over > 0.01)
      ? `<div class="bf-note" style="color:var(--danger)">⚠ 超出单卡 HBM +${F.fmtNum(v.over, 2)} GiB（已按总占用归一化显示）</div>`
      : "";
    return `<div class="budget-formula">` +
      `<div class="bf-head">KV Cache Memory</div>` +
      `<div class="bf-expr">= (hbm_memory(${g(v.hbm)}) − device_os_reserved(${g(v.os)}))`
      + ` × gpu_memory_utilization(${F.fmtNum(v.util, 2)})`
      + `<br>&nbsp;&nbsp;− weight_per_npu(${g(v.weight)})`
      + `<br>&nbsp;&nbsp;− peak_activation(${g(v.act)})`
      + `<br>&nbsp;&nbsp;− non_torch(${g(v.nt)})</div>` +
      `<div class="bf-result">= ${gr(v.kvAvail)}</div>` +
      `<div class="bf-note">其中 non_torch(${g(v.nt)}) = hccl(${g(v.memC.hccl)})`
      + ` + cann(${g(v.memC.cann)})</div>` +
      overNote +
      `</div>`;
  }

  /** 环形图扇区/图例 hover 双向联动。 */
  function bindDonutHover(host) {
    const donut = host.querySelector(".kv-donut");
    if (!donut) return;
    donut.addEventListener("mouseover", (e) => {
      const t = e.target.closest("[data-i]");
      if (!t || !donut.contains(t)) return;
      syncPair(donut, t.dataset.i, t.classList.contains("donut-slice") ? "slice" : "legend", true);
    });
    donut.addEventListener("mouseout", (e) => {
      const t = e.target.closest("[data-i]");
      if (!t || !donut.contains(t)) return;
      const rel = e.relatedTarget && e.relatedTarget.closest
        ? e.relatedTarget.closest("[data-i]") : null;
      if (rel && donut.contains(rel) && rel.dataset.i === t.dataset.i) return;
      syncPair(donut, t.dataset.i, t.classList.contains("donut-slice") ? "slice" : "legend", false);
    });
  }

  function render(kv) {
    const host = document.getElementById("kv-memory");
    if (!host) return;
    const zero = Boolean(KVC.app && KVC.app.state && KVC.app.state.zeroMode);
    // 权重清单加载中:沿用同一套环形图 + 公式结构,数值全部为 0
    if (zero) {
      const zc = {
        weight_per_npu_gb: 0, available_kv_gb: 0, peak_activation_gb: 0,
        non_torch_gb: 0, npu_graph_gb: 0, os_reserved_gb: 0,
      };
      host.innerHTML = donutHtml({ npu_hbm_gb: 0 }, zc, true) +
        budgetFormulaHtml({
          hbm: 0, os: 0, util: 0, weight: 0, nt: 0, act: 0, kvAvail: 0, over: 0,
          memC: { hccl: 0, aclgraph: 0, cann: 0 },
        });
      bindDonutHover(host);
      return;
    }
    const c = kv.combinations[0];

    // 手动指定的 KV Cache Memory:跳过预算链
    const kvMemOverride = (KVC.app && KVC.app.state) ? num(KVC.app.state.kvMemOverride) : null;
    let html;

    if (kvMemOverride !== null) {
      // 手动指定 KV Cache Memory:预算链不参与,直接按该值展示
      const bRow = (name, val) =>
        `<tr><td style="text-align:left">${esc(name)}</td><td>${esc(val)}</td></tr>`;
      html = donutHtml(kv, c) +
        `<table class="data"><thead><tr><th style="text-align:left">项目</th><th>数值</th></tr></thead><tbody>` +
        bRow("KV Cache Memory(每卡)", F.fmtGiB(kvMemOverride)) +
        bRow("= KV Cache Memory", F.fmtGiB(c.available_kv_gb)) +
        bRow("num_gpu_blocks", F.fmtTokens(c.num_blocks)) +
        `</tbody></table>`;
    } else {
      const memC = c.mem_components || (KVC.app && KVC.app.state && KVC.app.state.memComponents) || null;
      const hbm = Number(kv.npu_hbm_gb) || 0;
      const os = Number(c.os_reserved_gb) || 0;
      const util = Number(c.gpu_memory_utilization) || 0;
      const weight = Number(c.weight_per_npu_gb) || 0;
      const act = Number(c.peak_activation_gb) || 0;
      const nt = Number(c.non_torch_gb) || 0;
      const graph = Number(c.npu_graph_gb) || 0;
      const kvAvail = Number(c.available_kv_gb) || 0;
      const over = Math.max(0, (weight + kvAvail + act + nt + graph + os) - hbm);
      html = donutHtml(kv, c) + budgetFormulaHtml({
        hbm: hbm, os: os, util: util, weight: weight, nt: nt, act: act, kvAvail: kvAvail, over: over,
        memC: memC || { hccl: 0, aclgraph: 0, cann: 0 },
      });
    }

    host.innerHTML = html;
    bindDonutHover(host);
  }

  KVC.kvMemory = { render };
})(globalThis);
