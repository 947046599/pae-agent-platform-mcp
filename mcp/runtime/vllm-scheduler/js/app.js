// app.js — 主逻辑：状态管理 / 导入 / 参数面板 / 仿真调度 / 图表渲染
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const VPE = window.VPE, VPP = window.VPP, VPC = window.VPC;
  const C = VPC.colors;
  const initial = JSON.parse($('scheduler-input').textContent);

  // ---------- 工具 ----------
  const f2 = x => (x == null || !isFinite(x)) ? '—' : (+x).toFixed(2);
  const fmtInt = x => (x == null || !isFinite(x)) ? '—' : Math.round(x).toLocaleString('zh-CN');
  const num = (id, def) => { const x = parseFloat($(id).value); return isFinite(x) ? x : def; };

  // ---------- 状态 ----------
  const S = {
    ds: null,            // 当前数据集 {name, requests, conc}
    cal: null,           // 标定结果
    sim: null,           // 仿真结果 {reqs, steps, metrics}
    params: null,        // 当前服务化参数
    baseline: null,      // 基线 {params, metrics, concRun, label}
    obsTriple: null,     // 观测 [[arrival, first, end]...]
    groupPlot: false,
    dataVer: 0,          // 数据版本（Gantt carpet 缓存键）
    logBase: null,       // 服务化日志导入的基准参数 {mnbt, mns, mml, p, d}
    obsStats: null,      // 文本导入的 aisbench 实测统计 {data, name}
    pdMode: 'colocated', // colocated=PD混部 · disagg=PD分离
    logFound: { mixed: null, P: null, D: null },
  };
  const PAR_KEYS = ['dp', 'tp', 'pp', 'ep'];

  function parVal(prefix, key, def) {
    return Math.max(1, Math.round(num('p_' + prefix + '_' + key, def == null ? 1 : def)));
  }
  function readPar(prefix) {
    const o = {};
    PAR_KEYS.forEach(k => { o[k] = parVal(prefix, k, 1); });
    return o;
  }
  function setParFields(prefix, par) {
    if (!par) return;
    PAR_KEYS.forEach(k => {
      const el = $('p_' + prefix + '_' + k);
      if (el && par[k] != null && isFinite(par[k])) el.value = String(Math.max(1, Math.round(par[k])));
    });
  }
  function copyParPtoD() {
    setParFields('d', readPar('p'));
  }
  function defaultPar() { return { dp: 1, tp: 1, pp: 1, ep: 1 }; }
  function parFromFound(found, side) {
    if (!found) return defaultPar();
    if (side === 'D' && found.d && (found.d.dp != null || found.d.tp != null))
      return Object.assign(defaultPar(), found.d);
    if (side !== 'D' && found.p && (found.p.dp != null || found.p.tp != null))
      return Object.assign(defaultPar(), found.p);
    const nested = side === 'D' ? found.dParallel : found.pParallel;
    const out = defaultPar();
    PAR_KEYS.forEach(k => {
      if (nested && nested[k] != null) out[k] = nested[k];
      else if (found[k] != null) out[k] = found[k];
    });
    return out;
  }
  function setPdMode(mode, opts) {
    const next = mode === 'disagg' ? 'disagg' : 'colocated';
    const changed = S.pdMode !== next;
    S.pdMode = next;
    const disagg = next === 'disagg';
    const col = $('logDropColocated'), dis = $('logDropDisagg');
    if (col) col.hidden = disagg;
    if (dis) dis.hidden = !disagg;
    const rowD = $('parBlockD');
    if (rowD) rowD.hidden = !disagg;
    const head = $('parHeadP');
    if (head) head.textContent = disagg ? 'P 节点并行策略' : '并行策略';
    const tag = $('parModeTag');
    if (tag) tag.textContent = disagg ? 'PD分离 · P/D 分别配置' : 'PD混部 · P/D 相同';
    const hint = $('pdModeHint');
    if (hint) hint.textContent = disagg
      ? '分离：分别导入 P 节点与 D 节点启动日志'
      : '混部：一份服务化日志 · P/D 并行策略相同';
    document.querySelectorAll('input[name="pdMode"]').forEach(r => { r.checked = r.value === next; });
    if (!disagg) copyParPtoD();
    if (changed && !(opts && opts.silent)) scheduleSim(0);
    renderPrecision();
  }

  // =====================================================================
  // 数据集加载 / 标定
  // =====================================================================
  function loadDataset(ds) {
    S.ds = ds;
    ds.requests.sort((a, b) => a[0] - b[0]);
    S.obsTriple = ds.requests.map(r => [r[0], r[0] + r[1], r[0] + r[1] + r[2]]);
    S.baseline = null;
    // 重置工作负载假设（ISL/OSL 属于测试参数配置区）
    $('p_isl').value = '3500';
    $('p_osl').value = '';
    $('w_cv').value = '0.2';
    $('w_tpot').value = '';
    $('w_fixed').value = '0.5';
    recalibrate();
    applySuggest();
    if (S.logBase) applyLogParams(S.logBase);   // 已导入服务化日志 → 日志参数优先于建议值
    $('p_clientC').value = S.cal.C0;
    setRateField(S.cal);
    runSim();
    ganttFit();       // 以新数据集的 simDur/obsSpan 设全视野（在 runSim 之后）
    renderGantt();
    updateDsInfo();
  }

  // Request Rate 字段：数值 = 实测 λ，滑杆范围随数据集调整
  function setRateField(cal) {
    $('p_rate').value = Math.round(cal.lam * 100) / 100;
    const rMax = Math.max(10, Math.ceil(cal.lam * 4 * 10) / 10);
    $('p_rate_r').min = '0.1';
    $('p_rate_r').max = String(rMax);
    $('p_rate_r').step = '0.1';
    $('p_rate_r').value = String(Math.min(rMax, Math.max(0.1, Math.round(cal.lam * 10) / 10)));
  }

  function readCalOpts() {
    const tpotMs = parseFloat($('w_tpot').value);
    const osl = parseFloat($('p_osl').value);
    return {
      isl: Math.max(16, num('p_isl', 3500)),
      osl: isFinite(osl) && osl > 0 ? osl : 0,   // 0 = 按观测 decode ÷ TPOT 逐请求推导
      islCv: Math.max(0, num('w_cv', 0.2)),
      tpot: isFinite(tpotMs) && tpotMs > 0 ? tpotMs / 1000 : undefined,   // 空=自动
      fixedRatio: Math.min(0.95, Math.max(0.05, num('w_fixed', 0.5))),
    };
  }

  // 实测锚定条件（速度模型校准前提）：导入实测 TTFT/TPOT 且当前负载假设仍 = 实测锚定值。
  // 用户改动 ISL/OSL/TPOT 锚（负载 what-if）后实测 TTFT 不再适用 → 不校准（线性近似）。
  function anchorOk(cal, st) {
    if (!(st && st.ttft && st.ttft.mean != null && st.tpot && st.tpot.mean != null)) return false;
    const obsTpot = st.tpot.mean * (st.tpot.unit === 's' ? 1 : 0.001);
    const islOk = !(st.isl && st.isl.mean != null) || Math.abs(cal.isl - Math.max(16, Math.round(st.isl.mean))) < 1;
    const oslOk = cal.oslFixed === 0 || !(st.osl && st.osl.mean != null) ||
                  Math.abs(cal.oslFixed - Math.max(1, Math.round(st.osl.mean))) < 1;
    const tpotOk = Math.round(cal.tpot * 1000) === Math.round(obsTpot * 1000);   // 锚定字段为整数 ms
    return islOk && oslOk && tpotOk;
  }

  function recalibrate() {
    if (!S.ds) return;
    const cal = VPE.calibrate(S.ds, readCalOpts());
    // 速度模型校准：导入实测结果（含 TTFT/TPOT 均值）且当前负载假设仍 = 实测锚定值
    // 时，用双目标迭代把 prefill/decode 每 token 成本拆分校准到「仿真复现实测」。
    const st = S.obsStats && S.obsStats.data;
    if (anchorOk(cal, st)) {
      const obsTtft = st.ttft.mean * (st.ttft.unit === 's' ? 1 : 0.001);
      const obsTpot = st.tpot.mean * (st.tpot.unit === 's' ? 1 : 0.001);
      VPE.calibrateSpeed(cal, readParams(), { ttftMean: obsTtft, tpotMean: obsTpot });
    }
    S.cal = cal;
    S.dataVer++;
    applyCalToUI();
  }

  function applyCalToUI() {
    const cal = S.cal;
    $('w_tpot').placeholder = '自动: ' + Math.round(cal.tpot * 1000) + 'ms';
    const mode = cal.isClosed ? '闭环（静态并发压测，到达由完成驱动）' : '开环（按观测到达时间轴回放）';
    $('wlInfo').innerHTML =
      `<div class="wi">${mode} · 到达 λ=${f2(cal.lam)}/s · 爬坡 ${f2(cal.lamRamp)}/s · 峰值并发 C0=${cal.C0}</div>` +
      `<div class="wi">步时模型: F=${(cal.fixed * 1000).toFixed(0)}ms + decode ${(cal.perTokenDec * 1e6).toFixed(2)}µs/tok` +
      ` + prefill ${((cal.perTokenPre != null ? cal.perTokenPre : cal.perTokenDec) * 1e6).toFixed(2)}µs/tok` +
      (cal.ppBeta != null ? ` @mnbt=${fmtInt(cal.ppRefMnbt)}（幂律 β=${(+cal.ppBeta).toFixed(2)}：pp(mnbt) 随单步预算递减，NPU 大 batch 批效应）` : '') +
      `（TPOT 锚 ${Math.round(cal.tpot * 1000)}ms · 固定占比 ${f2(cal.fixedRatio)}）</div>` +
      (cal.speedCalib
        ? (cal.speedCalib.joint
          ? `<div class="wi">✓ 多工况联合校准（${cal.speedCalib.nConds} 工况）: 基准复现 TTFT ${f2(cal.speedCalib.ttft)}s · TPOT ${(cal.speedCalib.tpot * 1000).toFixed(1)}ms · prefill 每 token 成本 ≈ ${cal.speedCalib.ratio.toFixed(1)}× decode · pp(mnbt) = ${(cal.perTokenPre * 1e6).toFixed(0)}µs×(${fmtInt(cal.ppRefMnbt)}/mnbt)^${(+cal.ppBeta).toFixed(2)} —— what-if 已启用幂律批效应</div>`
          : `<div class="wi">✓ 速度模型校准（实测 TTFT/TPOT 双目标）: 基准复现 TTFT ${f2(cal.speedCalib.ttft)}s · TPOT ${(cal.speedCalib.tpot * 1000).toFixed(1)}ms（总偏差 ${(cal.speedCalib.err * 100).toFixed(1)}%）· prefill 每 token 成本 ≈ ${cal.speedCalib.ratio.toFixed(1)}× decode</div>`)
        : `<div class="wi">自检: 模型 TTFT ${f2(cal.modelTtft)}s vs 观测 P50 ${f2(cal.obsTtft.p50)}s${S.obsStats && S.obsStats.data && S.obsStats.data.ttft ? '（速度校准需 TPOT 锚与实测一致）' : ''}</div>`) +
      `<div class="wi">OSL: ${cal.oslFixed > 0 ? `固定 ${fmtInt(cal.oslFixed)} tok（测试参数配置 · 输出等长）` : `推导 P50/P90/P99 = ${fmtInt(cal.obsOsl.p50)}/${fmtInt(cal.obsOsl.p90)}/${fmtInt(cal.obsOsl.p99)} tok`}</div>`;
    renderObsPanel();
  }

  // aisbench 请求分布图数据面板：导入/内置数据集的实测关键指标。
  // 修改服务化参数后的仿真指标（上方指标卡、直方图）以此为对比基准。
  // 布局：总体小格（横排）→ 分位数矩阵表（行 = 指标，列 = 均值+P25–P99，均值列高亮）
  //       → TPOT/OSL 小表（导入含实测 TPOT/OutputTokens 的 aisbench 结果后为实测，否则假设推导）
  // 指标名与 aisbench 对齐：E2EL = 单请求端到端耗时（= TTFT + Decode 生成段）；
  // TPOT = 每 token 生成间隔（= Decode ÷ (OutputTokens−1)），分布图不含 token 数、
  // 只有导入 aisbench 实测结果（打屏/汇总表）后才显示实测 TPOT 行
  function renderObsPanel() {
    const cal = S.cal;
    if (!cal) { $('obsPanel').innerHTML = ''; return; }
    const t = cal.obsTtft, d = cal.obsDd, e = cal.obsE2e, o = cal.obsOsl;
    const st = S.obsStats && S.obsStats.data;   // 导入的 aisbench 实测统计（TPOT/OSL 实测来源）
    // 总体：横排小格
    const stat = (k, v) => `<div class="obStat"><i>${k}</i><b>${v}</b></div>`;
    let html = `<div class="obStats">` +
      stat('请求总数', fmtInt(cal.nReqs)) +
      stat('最大并发 C0', fmtInt(cal.C0) + ' · 均 ' + f2(cal.Cbar)) +
      stat('总时长', VPC.fmtT(cal.obsSpan)) +
      stat('到达速率 λ', f2(cal.lam) + ' req/s') +
      stat('压测模式', cal.isClosed ? '闭环（静态并发）' : '开环') +
      `</div>`;
    // 分位数矩阵：指标 × (均值 + P25–P99)；均值列 = 关键指标（高亮）
    const COLS = [['mean', '均值'], ['p25', 'P25'], ['p50', 'P50'], ['p75', 'P75'], ['p90', 'P90'], ['p99', 'P99']];
    const mrow = (name, obj) =>
      `<tr><td>${name}</td>` + COLS.map(c =>
        `<td class="num${c[0] === 'mean' ? ' meanCol' : ''}">${f2(obj[c[0]])}</td>`).join('') + '</tr>';
    // 实测 TPOT（ms，来自导入的 aisbench 结果）→ 与分布图口径的行并列展示
    const stTpot = st && st.tpot;
    const tpotRow = stTpot ? (() => {
      const mul = stTpot.unit === 's' ? 1000 : 1;
      const c = {};
      COLS.forEach(x => { c[x[0]] = stTpot[x[0]] != null ? stTpot[x[0]] * mul : null; });
      return mrow('TPOT 每 token 间隔 (ms)·实测', c);
    })() : '';
    html += `<table class="obTable"><thead><tr><th style="min-width:120px">指标（实测）</th>` +
      COLS.map(c => `<th${c[0] === 'mean' ? ' class="meanCol"' : ''}>${c[1]}</th>`).join('') +
      `</tr></thead><tbody>` +
      mrow('TTFT 首字延迟 (s)', t) +
      mrow('Decode 生成段 (s)·= E2EL − TTFT', d) +
      mrow('E2EL 单请求总耗时 (s)', e) +
      tpotRow +
      `</tbody></table>`;
    // TPOT / OSL：来源感知（实测导入 vs 假设推导）
    const stOsl = st && st.osl;
    const hrow = (k, v) => `<tr><td>${k}</td><td class="num">${v}</td></tr>`;
    html += `<div class="obSec">TPOT / OSL（${stTpot || stOsl ? '实测 · aisbench 结果导入' : '假设推导，非实测'}）</div>` +
      `<table class="obTable"><tbody>` +
      hrow('TPOT 锚' + (stTpot ? '（实测）' : ''), Math.round(cal.tpot * 1000) + 'ms' + (!stTpot && cal.isQueued ? '（排队数据集·不可靠）' : '')) +
      hrow('OSL ' + (cal.oslFixed > 0 ? (stOsl ? '（实测 OutputTokens）' : '（用户设定）') : '（= Decode ÷ TPOT）'),
        cal.oslFixed > 0 ? fmtInt(cal.oslFixed) + ' tok' : `P50/P90/P99 = ${fmtInt(o.p50)} / ${fmtInt(o.p90)} / ${fmtInt(o.p99)} tok`) +
      `</tbody></table>`;
    $('obsPanel').innerHTML = html;
  }

  // 「aisbench 测试结果」面板：文本导入（dropStats）的实测统计，
  // 排布与 aisbench.log 打屏同构：
  //   Performance Parameters 表（行 = 指标 E2EL/TTFT/TPOT/ITL/InputTokens/OutputTokens/
  //     OutputTokenThroughput…，列 = Average/Min/Max/Median/P75/P90/P99/N，Average 列高亮）
  //   + Common Metrics 总体小格（时长 / 请求数 / 并发 / 吞吐）+ 实测锚定徽标
  function renderStatsPanel() {
    const el = $('statsPanel');
    if (!el) return;
    if (!S.obsStats) {
      el.innerHTML = '<div class="stEmpty">尚未导入 aisbench 实测结果</div>';
      return;
    }
    const st = S.obsStats.data;
    let html = '';
    // 实测锚定徽标（ISL / OSL / TPOT / Request Rate 已按实测填入对应参数）
    const anch = [];
    if (st.isl && st.isl.mean != null) anch.push('ISL=' + fmtInt(Math.round(st.isl.mean)));
    if (st.osl && st.osl.mean != null) anch.push('OSL=' + fmtInt(Math.round(st.osl.mean)));
    if (st.tpot && st.tpot.mean != null)
      anch.push('TPOT=' + fmtInt(Math.round(st.tpot.mean * (st.tpot.unit === 's' ? 1000 : 1))) + 'ms');
    if (st.requestRate != null) anch.push('Rate=' + st.requestRate + ' req/s');
    if (anch.length) html += `<span class="stAnchor">已按实测锚定：${anch.join(' · ')}（测试参数 / 工作负载假设区）</span>`;
    // Performance Parameters 表：与 aisbench.log 打屏同构（行 = 指标，列 = 统计量）
    const DEF_LABEL = { e2e: 'E2E', ttft: 'TTFT', tpot: 'TPOT', itl: 'ITL', decode: 'Decode',
      isl: '输入 Tokens', osl: '输出 Tokens', reqTput: '每请求输出吞吐' };
    const ROW_ORDER = ['e2e', 'ttft', 'tpot', 'itl', 'decode', 'isl', 'osl', 'reqTput'];
    const COLS = [['mean', 'Average'], ['min', 'Min'], ['max', 'Max'], ['p50', 'Median'],
      ['p75', 'P75'], ['p90', 'P90'], ['p99', 'P99'], ['n', 'N']];
    const fmtVal = x => x == null ? '—' :
      (Math.abs(x) >= 10000 ? Math.round(x).toLocaleString('zh-CN') : String(+(+x).toFixed(2)));
    const mKeys = ROW_ORDER.filter(k => st[k] && Object.keys(st[k]).some(x => x !== 'unit' && x !== 'label'));
    if (mKeys.length) {
      // TTFT / TPOT 行为关键延迟指标（用户指定对比项）→ 整行 + 均值单元格双重强调
      const KEY_ROWS = { ttft: true, tpot: true };
      const rows = mKeys.map(k => {
        const s = st[k];
        const unit = s.unit || (k === 'reqTput' ? 'token/s' : '');
        const label = escapeHtml((s.label || DEF_LABEL[k]) + (unit ? ' (' + unit + ')' : ''));
        return `<tr${KEY_ROWS[k] ? ' class="keyRow"' : ''}><td>${label}</td>` + COLS.map(c =>
          `<td class="num${c[0] === 'mean' ? ' meanCol' : ''}">${s[c[0]] != null ? fmtVal(s[c[0]]) : '—'}</td>`).join('') + '</tr>';
      }).join('');
      html += `<div class="obSec">Performance Parameters（每请求分布）· 来源 ${escapeHtml(S.obsStats.name)}</div>` +
        `<table class="obTable"><thead><tr><th></th>` +
        COLS.map(c => `<th${c[0] === 'mean' ? ' class="meanCol"' : ''}>${c[1]}</th>`).join('') +
        `</tr></thead><tbody>${rows}</tbody></table>`;
    }
    // Common Metrics 总体（Benchmark Duration / 请求数 / 并发 / 总体吞吐）；汇总表缺的项从兼容字段兜底
    // 吞吐类小格（Request / Prefill / Input / Output / Total Throughput）高亮 —— 用户指定的关键对比项
    const fmtDurC = v => v > 10000 ? f2(v / 1000) + ' s' : f2(v) + (v >= 600 ? ' s' : ' ms');
    const cItems = [];   // [名称, 值, 高亮]
    const c = st.common || {};
    if (c.dur != null) cItems.push(['Benchmark Duration', fmtDurC(c.dur), '']);
    const nTotal = c.n != null ? c.n : st.n;
    if (nTotal != null) cItems.push(['Total Requests', fmtInt(nTotal), '']);
    if (c.nFailed != null || c.nSuccess != null)
      cItems.push(['Failed / Success', fmtInt(c.nFailed || 0) + ' / ' + fmtInt(c.nSuccess != null ? c.nSuccess : nTotal), '']);
    if (c.concAvg != null || c.maxConc != null)
      cItems.push(['Concurrency / Max', (c.concAvg != null ? f2(c.concAvg) : '—') + ' / ' + (c.maxConc != null ? fmtInt(c.maxConc) : '—'), '']);
    if (c.reqTput != null) cItems.push(['Request Throughput', f2(c.reqTput) + ' req/s', ' hl']);
    if (c.totIn != null) cItems.push(['Total Input Tokens', fmtInt(c.totIn), '']);
    if (c.preTput != null) cItems.push(['Prefill Token Throughput', fmtInt(c.preTput) + ' tok/s', ' hl']);
    if (c.inTput != null) cItems.push(['Input Token Throughput', fmtInt(c.inTput) + ' tok/s', ' hl']);
    if (c.totOut != null) cItems.push(['Total Generated Tokens', fmtInt(c.totOut), '']);
    if (c.outTput != null) cItems.push(['Output Token Throughput', fmtInt(c.outTput) + ' tok/s', ' hl']);
    else if (st.throughput != null) cItems.push(['Output Token Throughput', f2(st.throughput) + ' tok/s', ' hl']);
    if (c.totTput != null) cItems.push(['Total Token Throughput', fmtInt(c.totTput) + ' tok/s', ' hl']);
    if (cItems.length) {
      html += `<div class="obSec">Common Metrics（总体）</div><div class="obStats">` +
        cItems.map(x => `<div class="obStat${x[2]}"><i>${x[0]}</i><b>${x[1]}</b></div>`).join('') + `</div>`;
    }
    el.innerHTML = html;
  }

  function applySuggest() {
    const cal = S.cal, sg = cal.suggest;
    setPair('p_mnbt', 'p_mnbt_r', sg.mnbt);
    setPair('p_mns', 'p_mns_r', cal.C0);
    setPair('p_mml', 'p_mml_r', sg.mml);
    resetAdvancedParams();
    $('p_mode').value = 'closed';
    syncRowVisibility();
  }

  // =====================================================================
  // 复位：模块级（各区块回初始值）与全局（全部模块 + 基线）
  // 「初始值」= 当前数据集的默认配置：
  //   服务化参数优先回日志导入的基准值，否则回建议参数
  // =====================================================================
  function resetTestParams() {
    if (!S.cal) return;
    $('p_mode').value = 'closed';
    $('p_clientC').value = S.cal.C0;
    setRateField(S.cal);
    $('p_isl').value = '3500';
    $('p_osl').value = '';
    $('p_reqnum').value = '';
    syncRowVisibility();
  }

  function resetServiceParams() {
    if (!S.cal) return;
    const lb = S.logBase, sg = S.cal.suggest;
    setPair('p_mnbt', 'p_mnbt_r', lb && lb.mnbt != null ? lb.mnbt : sg.mnbt);
    setPair('p_mns', 'p_mns_r', lb && lb.mns != null ? lb.mns : S.cal.C0);
    setPair('p_mml', 'p_mml_r', lb && lb.mml != null ? lb.mml : sg.mml);
    setParFields('p', (lb && lb.p) || defaultPar());
    setParFields('d', (lb && lb.d) || ((lb && lb.p) || defaultPar()));
    if (S.pdMode !== 'disagg') copyParPtoD();
  }

  function resetAdvancedParams() {
    if (!S.cal) return;
    const lb = S.logBase;
    $('p_kv').value = lb && lb.kvTokens != null ? lb.kvTokens : S.cal.suggest.kvTokens;
    $('p_bs').value = lb && lb.blockSize != null ? lb.blockSize : 16;
    $('p_chunked').checked = true;
    $('p_longTh').value = '0';
    $('p_policy').value = 'fcfs';
    $('p_srfTh').value = String(Math.round(S.cal.isl));
    $('p_longWait').value = '0';
    $('p_prefix').checked = lb && lb.prefixCaching != null ? lb.prefixCaching : true;
    $('p_prefixHit').value = '0.8';
    syncRowVisibility();
  }

  function resetWorkload() {
    $('w_cv').value = '0.2';
    $('w_tpot').value = '';
    $('w_fixed').value = '0.5';
  }

  function resetAll() {
    if (!S.cal) return;
    // 顺序：先恢复工作负载假设 + 测试参数（含 ISL/OSL）并重标定 → 建议值基于默认假设
    // → 再复位各服务化参数模块
    resetWorkload();
    resetTestParams();
    recalibrate();
    resetServiceParams();
    resetAdvancedParams();
    S.baseline = null;
    $('baseInfo').textContent = '';
    runSim();
    ganttFit();          // 时长可能变化 → Gantt 回全视野
    renderGantt();
  }

  function updateDsInfo() {
    const cal = S.cal, o = cal.obsTtft;
    $('dsInfo').innerHTML =
      `<b>${fmtInt(cal.nReqs)}</b> 请求 · 跨度 <b>${VPC.fmtT(cal.obsSpan)}</b> · ` +
      `观测 TTFT P50/P90/P99 = <b>${f2(o.p50)} / ${f2(o.p90)} / ${f2(o.p99)}s</b> · ` +
      `峰值并发 <b>C0=${cal.C0}</b> · ${cal.isClosed ? '闭环压测' : '开环'}`;
  }

  // =====================================================================
  // 参数读取 / 警示
  // =====================================================================
  function readParams() {
    const modeSel = $('p_mode').value;
    const mode = (modeSel === 'open' || modeSel === 'rate') ? modeSel : 'closed';
    return {
      mnbt: Math.max(16, Math.round(num('p_mnbt', 8192))),
      mns: Math.max(1, Math.round(num('p_mns', 256))),
      mml: Math.max(64, Math.round(num('p_mml', 8192))),
      kvTokens: Math.max(1024, Math.round(num('p_kv', 1e9))),
      blockSize: Math.max(1, Math.round(num('p_bs', 16))),
      chunked: $('p_chunked').checked,
      longTh: Math.max(0, Math.round(num('p_longTh', 0))),
      maxPP: 1,                                   // 昇腾平台强制
      policy: $('p_policy').value === 'srf' ? 'srf' : 'fcfs',
      srfTh: Math.max(1, Math.round(num('p_srfTh', 2048))),
      longMaxWaitMs: Math.max(0, num('p_longWait', 0)),
      prefixCache: $('p_prefix').checked,
      prefixHit: Math.min(1, Math.max(0, num('p_prefixHit', 0.8))),
      mode: mode,
      rate: Math.max(0.01, num('p_rate', S.cal ? S.cal.lam : 1)),   // rate 模式：到达速率
      clientC: Math.max(1, Math.round(num('p_clientC', S.cal ? S.cal.C0 : 256))),
      reqNum: Math.max(0, Math.round(num('p_reqnum', 0))),          // 仿真请求总数；0 = 数据集全部
      pdMode: S.pdMode,
      pParallel: readPar('p'),
      dParallel: S.pdMode === 'disagg' ? readPar('d') : readPar('p'),
    };
  }

  // ---------- 参数基准徽标 ----------
  // 服务化参数：基准来自导入的服务化启动日志；未导入时声明「未导入」
  // 测试参数：基准来自当前数据集实测（λ / C0），始终可用
  function badge(id, base, cur, fmt) {
    const el = $(id);
    if (!el) return;
    if (base == null || !isFinite(base)) { el.textContent = '基准 未导入'; el.className = 'pbase'; return; }
    // base=0（如 Request Rate 基准 rr=0 闭环不限速）避免除零：偏差退化为当前值展示
    const d = base === 0 ? (cur === 0 ? 0 : cur > 0 ? Infinity : -Infinity)
                         : (cur - base) / Math.abs(base) * 100;
    if (Math.abs(d) < 0.5) {
      el.className = 'pbase set';
      el.textContent = '基准 ' + fmt(base);
    } else if (!isFinite(d)) {
      el.className = 'pbase diff';
      el.textContent = '基准 ' + fmt(base) + ' · 当前 ' + fmt(cur);
    } else {
      el.className = 'pbase diff';
      el.textContent = '基准 ' + fmt(base) + ' · 当前 ' + (d > 0 ? '+' : '') + d.toFixed(0) + '%';
    }
  }
  function updateParamBaselines() {
    const p = S.params;
    if (!p) return;
    const lb = S.logBase;
    badge('b_mnbt', lb && lb.mnbt != null ? lb.mnbt : null, p.mnbt, fmtInt);
    badge('b_mns', lb && lb.mns != null ? lb.mns : null, p.mns, fmtInt);
    badge('b_mml', lb && lb.mml != null ? lb.mml : null, p.mml, fmtInt);
    const pp = p.pParallel || defaultPar();
    const dd = p.dParallel || pp;
    const bp = lb && lb.p, bd = lb && lb.d;
    PAR_KEYS.forEach(k => {
      badge('b_p_' + k, bp && bp[k] != null ? bp[k] : null, pp[k], fmtInt);
      badge('b_d_' + k, bd && bd[k] != null ? bd[k] : null, dd[k], fmtInt);
    });
    badge('b_kv', lb && lb.kvTokens != null ? lb.kvTokens : null, p.kvTokens, fmtInt);
    badge('b_bs', lb && lb.blockSize != null ? lb.blockSize : null, p.blockSize, fmtInt);
    if (S.cal) {
      // 实测基准优先（导入 aisbench 结果后）：ISL/OSL ← Input/Output Tokens、
      // Rate ← request rate、Concurrency ← Max Concurrency、ReqNum ← Total Requests；
      // 未导入时 ISL/OSL/ReqNum 无实测基准（分布图不含 token 数），Rate/并发回数据集观测值
      const stO = S.obsStats && S.obsStats.data;
      const cO = stO && stO.common ? stO.common : {};
      const islBase = stO && stO.isl && stO.isl.mean != null ? stO.isl.mean : null;
      const oslBase = stO && stO.osl && stO.osl.mean != null ? stO.osl.mean : null;
      badge('b_isl', islBase, S.cal.isl, fmtInt);
      badge('b_osl', oslBase, S.cal.oslFixed > 0 ? S.cal.oslFixed : S.cal.obsOsl.p50, fmtInt);
      badge('b_rate', stO && stO.requestRate != null ? stO.requestRate : S.cal.lam, p.rate,
            x => +x === 0 ? '0（闭环不限速）' : (+x).toFixed(2) + ' req/s');
      badge('b_clientC', cO.maxConc != null ? cO.maxConc : S.cal.C0, p.clientC, fmtInt);
      badge('b_reqnum', cO.n != null ? cO.n : (stO && stO.n), p.reqNum > 0 ? p.reqNum : S.cal.nReqs, fmtInt);
    }
    $('bsHint').textContent = `KV 块粒度 ${fmtInt(p.blockSize)}（vllm 默认 16 · 昇腾常见 128）· 影响准入检查与抢占`;
  }

  function updateWarnings() {
    const p = S.params, cal = S.cal, out = [];
    const islMax = Math.round(cal.isl * (1 + Math.sqrt(3) * cal.islCv));
    if (cal.isQueued && !$('w_tpot').value) out.push(`排队数据集（TTFT P10=${f2(cal.obsTtft.p10)}s，${f2(cal.ddP50)}s decode）：TTFT 被排队主导，自动 TPOT 锚不可靠，已暂按 OSL≈256 假设（${Math.round(cal.tpot * 1000)}ms）。请按实际输出长度在「工作负载假设」中手动设置 TPOT 锚（OSL×TPOT ≈ decode 时长）`);
    if (p.mnbt < islMax) out.push(`mnbt(${fmtInt(p.mnbt)}) &lt; 最长 ISL≈${fmtInt(islMax)}：昇腾 max_num_partial_prefills=1，长请求无法分步喂入 → 永久排队（停滞风险）`);
    if (p.mml < cal.isl + cal.obsOsl.p50) out.push(`mml(${fmtInt(p.mml)}) &lt; ISL+OSL_P50≈${fmtInt(cal.isl + cal.obsOsl.p50)}：多数请求将被长度截断`);
    if (p.kvTokens < cal.C0 * (cal.isl + cal.obsOsl.p90)) out.push(`KV(${fmtInt(p.kvTokens)} tok) &lt; 稳态需求≈${fmtInt(cal.C0 * (cal.isl + cal.obsOsl.p90))} tok：预期出现抢占，TTFT 尾部恶化`);
    if (p.mns < cal.C0 * 0.9) out.push(`mns(${fmtInt(p.mns)}) &lt; 观测稳态并发 C0=${cal.C0}：吞吐受限`);
    if (p.longTh > 0 && p.longTh < islMax) out.push(`long-prefill-threshold=${fmtInt(p.longTh)}：单请求单步最多喂 ${fmtInt(p.longTh)} token，长请求分 2 步入场`);
    // 同轮校验：分布图请求数 ≠ 实测 Total Requests → 两者可能来自不同轮压测（混轮，
    // 09 篇 §5：第一/二组分布图来自 TPOT 翻倍的退化轮，与 aisbench.log 非同轮）
    if (S.obsStats && S.obsStats.data) {
      const stN = S.obsStats.data.common && S.obsStats.data.common.n != null
        ? S.obsStats.data.common.n : S.obsStats.data.n;
      if (stN != null && Math.round(stN) !== cal.nReqs)
        out.push(`分布图请求数 ${fmtInt(cal.nReqs)} ≠ 实测结果 Total Requests ${fmtInt(stN)}：两者可能<b>非同轮</b>压测（负载形状与校准锚来自不同轮次，09 篇 §5）—— 请核对同轮数据`);
    }
    $('warnings').innerHTML = out.length ? out.map(s => '<div class="warn">⚠ ' + s + '</div>').join('') : '';
  }

  // =====================================================================
  // 仿真调度（防抖）
  // =====================================================================
  let simTimer = null, recalTimer = null;
  function scheduleSim(delay) {
    clearTimeout(simTimer);
    simTimer = setTimeout(() => { simTimer = null; runSim(); }, delay == null ? 400 : delay);
  }
  function scheduleRecal(delay) {
    clearTimeout(recalTimer);
    recalTimer = setTimeout(() => { recalTimer = null; recalibrate(); runSim(); }, delay == null ? 600 : delay);
  }

  function runSim() {
    if (!S.cal) return;
    S.params = readParams();
    updateWarnings();
    S.sim = VPE.simulate(S.cal, S.params);
    updateParamBaselines();
    renderAll();
  }

  function renderAll() {
    if (!S.sim) return;
    renderPrecision();
    renderCards();
    renderBanner();
    renderGantt();
    renderConc();
    renderTokens();
    renderKv();
    renderHists();
  }

  function simPrecision() {
    const hasProfiling = S.groupPlot && initial.hasProfiling;
    const hasPlot = Boolean(S.ds);
    return {
      tier: hasPlot && hasProfiling ? 'hybrid' : (hasPlot ? 'scheduler' : 'none'),
      pdMode: S.pdMode,
      hasProfiling,
      hasPlot,
      devicePhases: hasProfiling ? initial.devicePhases : null,
    };
  }
  function fmtPhaseMs(p) {
    if (!p || p.meanUs == null) return '—';
    if (p.meanUs >= 1e6) return (p.meanUs / 1e6).toFixed(2) + 's';
    if (p.meanUs >= 1e3) return (p.meanUs / 1e3).toFixed(1) + 'ms';
    return Math.round(p.meanUs) + 'µs';
  }
  function renderPrecision() {
    var el = $('simPrecision');
    if (!el) return;
    var p = simPrecision();
    var pd = p.pdMode === 'disagg' ? 'PD分离' : 'PD混部';
    el.className = p.tier === 'hybrid' ? 'hy' : '';
    var ph = p.devicePhases;
    var phLine = '';
    if (ph && (ph.nPrefill || ph.nDecode)) {
      phLine = ' 负载分析：Prefill ×' + ph.nPrefill + ' 均 ' + fmtPhaseMs(ph.prefill)
        + ' · Decode ×' + ph.nDecode + ' 均 ' + fmtPhaseMs(ph.decode)
        + (ph.mixedPrefillMayIncludeDecode ? '（Prefill 标签可能含混跑 decode）' : '') + '。';
    }
    if (p.tier === 'none') {
      el.innerHTML = '<b>' + pd + '</b> · 未挂载请求分布图，无法仿真 TTFT/TPOT。请导入 aisbench 分布图。';
      return;
    }
    if (p.pdMode === 'disagg') {
      el.innerHTML = '<b>' + pd + '</b> · 引擎仍按混部统一调度计算 TTFT/TPOT，分离两侧不抢同一份 mnbt。'
        + (p.hasProfiling
          ? ' 已挂 Profiling：右侧助手可结合算子分析 P/D，但不要把混部 leftover 套到 decode 节点。' + phLine
          : ' 未挂 Profiling：助手按分离策略讲方向，数字不是分侧压测绝对值。');
      return;
    }
    if (p.tier === 'hybrid') {
      el.innerHTML = '<b>' + pd + '</b> · 调度仿真 + 本组 Profiling。指标卡随 mnbt/mns 变化。'
        + phLine
        + ' 逐步 <code>T(n_pre, n_dec)</code> 尚未接入，TTFT/TPOT 仍是调度模型，不是 NPU 逐步锚。';
      return;
    }
    el.innerHTML = '<b>' + pd + '</b> · 调度仿真（无 Profiling）。改 mnbt/mns 看排队与 TTFT/TPOT 方向；'
      + '要结合 Prefill/Decode 算子耗时，请在工作台同组挂载 Profiling。';
  }

  // =====================================================================
  // 指标卡片 / 警示条
  // =====================================================================
  function renderCards() {
    const m = S.sim.metrics, cal = S.cal;
    const base = (S.baseline && $('showBase').checked) ? S.baseline.metrics : null;
    function card(l, v, sub, key, keyCard, vsDelta) {
      let d = '';
      if (base && key) {
        const b = base[key], c = m[key];
        if (isFinite(b) && isFinite(c)) {
          const pct = b === 0 ? (c === 0 ? 0 : (c > 0 ? Infinity : -Infinity))
            : (c - b) / Math.abs(b) * 100;
          if (Math.abs(pct) >= 0.5) {
            const up = pct > 0;
            d = `<span class="cd ${up ? 'up' : 'down'}">${up ? '▲' : '▼'} ${isFinite(pct) ? Math.abs(pct).toFixed(0) + '%' : fmtInt(Math.abs(c))} 基线</span>`;
          }
        }
      }
      const comparison = (vsDelta || '') + d;
      return `<div class="card${keyCard ? ' key' : ''}"><div class="clt">${l}</div><div class="cv">${v}</div>` +
        (sub ? `<div class="cs">${sub}</div>` : '') +
        (comparison ? `<div class="clb">${comparison}</div>` : '') + '</div>';
    }
    // E2EL = 单请求端到端耗时均值（arrival → 完成，含排队；aisbench 口径 E2EL = TTFT+Decode）；
    // 全部请求执行完毕的总耗时是「总时长」卡（与 Benchmark Duration 同性质）
    // 分位数明细看下方直方图与 aisbench 请求分布图数据面板；卡片顺序固定，便于测试与浏览。
    const stO = S.obsStats && S.obsStats.data;
    const stTtft = stO && stO.ttft && stO.ttft.mean != null ? stO.ttft.mean * (stO.ttft.unit === 's' ? 1 : 0.001) : null;
    const stTpotMs = stO && stO.tpot && stO.tpot.mean != null ? stO.tpot.mean * (stO.tpot.unit === 's' ? 1000 : 1) : null;
    const stE2e = stO && stO.e2e && stO.e2e.mean != null ? stO.e2e.mean * (stO.e2e.unit === 's' ? 1 : 0.001) : null;
    const stOutTput = stO ? (stO.common && stO.common.outTput != null ? stO.common.outTput : stO.throughput) : null;
    const stDur = stO && stO.common && stO.common.dur != null ? (stO.common.dur > 10000 ? stO.common.dur / 1000 : stO.common.dur) : null;
    const vsObs = (simV, obsV) => {
      if (obsV == null || !isFinite(obsV) || obsV === 0 || !isFinite(simV)) return '';
      const pct = (simV - obsV) / Math.abs(obsV) * 100;
      if (Math.abs(pct) < 0.5) return '<span class="cd flat">≈ 实测</span>';
      const up = simV > obsV;
      return `<span class="cd ${up ? 'up' : 'down'}">${up ? '▲' : '▼'} ${Math.abs(pct).toFixed(0)}% 实测</span>`;
    };
    const cards = [
      card('TTFT 均值', f2(m.ttftMean) + 's',
        (stTtft != null ? '实测 ' + f2(stTtft) + 's' : '观测 ' + f2(cal.obsTtft.mean) + 's'),
        'ttftMean', true, vsObs(m.ttftMean, stTtft)),
      card('TPOT 均值', Math.round(m.tpotMean * 1000) + 'ms',
        (stTpotMs != null ? '实测 ' + f2(stTpotMs) + 'ms' : '锚 ' + Math.round(cal.tpot * 1000) + 'ms'),
        'tpotMean', true, vsObs(m.tpotMean * 1000, stTpotMs)),
      card('E2EL 均值', f2(m.e2eMean) + 's',
        (stE2e != null ? '实测 ' + f2(stE2e) + 's' : '观测 ' + f2(cal.obsE2e.mean) + 's'),
        'e2eMean', true, vsObs(m.e2eMean, stE2e)),
      card('输出吞吐', f2(m.throughput) + ' tok/s',
        (stOutTput != null ? '实测 ' + f2(stOutTput) + ' tok/s' : '观测 ' + f2(cal.lam * (cal.isl + (cal.oslFixed > 0 ? cal.oslFixed : cal.obsOsl.p50))) + ' tok/s'),
        'throughput', true, vsObs(m.throughput, stOutTput)),
      card('总时长', VPC.fmtT(m.simDur),
        (stDur != null ? '实测 ' + f2(stDur) + 's' : '观测 ' + VPC.fmtT(cal.obsSpan)),
        'simDur', false, vsObs(m.simDur, stDur)),
      card('完成', fmtInt(m.done) + ' / ' + fmtInt(m.n), m.capped ? `截断 ${fmtInt(m.capped)}` : '', 'done'),
      card('抢占', fmtInt(m.preempts), '', 'preempts'),
      card('仿真耗时', m.wallMs + 'ms', '', null),
    ];
    $('cards').innerHTML = cards.join('');
  }

  function renderBanner() {
    const m = S.sim.metrics, el = $('banner');
    if (m.breakReason === 'all_done') { el.hidden = true; return; }
    el.hidden = false;
    let msg, advice;
    if (m.breakReason === 'stalled') {
      msg = `仿真停滞：仅完成 ${fmtInt(m.done)}/${fmtInt(m.n)} 个请求`;
      advice = `可能原因：max-num-batched-tokens(${fmtInt(S.params.mnbt)}) 小于请求 ISL（最长约 ${fmtInt(Math.round(S.cal.isl * (1 + Math.sqrt(3) * S.cal.islCv)))}）。昇腾平台 max_num_partial_prefills 强制为 1，长请求无法分多步喂入 → 建议增大 mnbt（≥ ${fmtInt(Math.ceil(S.cal.isl * 1.3 / 1024) * 1024)}）。`;
    } else if (m.breakReason === 'max_steps') {
      msg = `仿真达到步数上限：完成 ${fmtInt(m.done)}/${fmtInt(m.n)}（排队持续增长）`;
      advice = '请求消化速率低于到达速率：可增大 mnbt / KV 容量，或降低客户端并发。';
    } else {
      msg = `仿真达到时间上限：完成 ${fmtInt(m.done)}/${fmtInt(m.n)}`;
      advice = '当前参数组合无法消化该负载，队列持续增长。';
    }
    el.innerHTML = `<b>${msg}</b>${advice ? '<div class="bw">' + advice + '</div>' : ''}`;
  }

  // =====================================================================
  // Gantt（请求时间线）：direct（行数少）/ agg（聚合 carpet）双模式
  // =====================================================================
  const gantt = () => $('gantt');
  let gv = { t0: 0, t1: 100 };      // 当前视野
  let gLayout = null;               // 缓存布局
  let ganttCache = null;            // carpet 像素缓存
  let hoverRow = -1;
  let ganttRaf = false;

  function ganttFit() {
    // 全视野 = max(仿真总时长, 观测跨度)——与 aisbench 原图 xaxis range 一致；
    // loadDataset 时 S.sim 可能尚未运行（首次加载），用 obsSpan 兜底
    const end = Math.max(S.sim ? S.sim.metrics.simDur : 0, S.cal ? S.cal.obsSpan : 0, 10);
    gv = { t0: -end * 0.002, t1: end * 1.02 };
  }
  function scheduleGantt() {
    if (ganttRaf) return;
    ganttRaf = true;
    requestAnimationFrame(() => { ganttRaf = false; renderGantt(); });
  }

  function renderGantt() {
    if (!S.sim) return;
    const canvas = gantt();
    const { ctx, w, h } = VPC.setup(canvas);
    const padL = 64, padR = 10, padT = 8, padB = 34;
    const plotW = Math.max(10, Math.floor(w - padL - padR));
    const plotH = Math.max(10, Math.floor(h - padT - padB));
    gLayout = { padL: padL, padT: padT, plotW: plotW, plotH: plotH };
    const span = Math.max(1e-6, gv.t1 - gv.t0);
    const t2x = t => padL + (t - gv.t0) / span * plotW;
    const reqs = S.sim.reqs, n = reqs.length;
    const endT = S.sim.metrics.simDur;

    ctx.fillStyle = '#fafbfc';
    ctx.fillRect(padL, padT, plotW, plotH);

    if (n <= plotH) drawGanttDirect(ctx, reqs, { t2x, padL, padT, plotW, plotH, endT });
    else drawGanttAgg(ctx, reqs, { t2x, padL, padT, plotW, plotH, endT });

    // 观测首字包络（绿色：每个观测请求的首 token 绝对时刻 = 到达 + 实测 TTFT；行起点到绿线水平距离 = TTFT）
    if ($('showObs').checked && S.obsTriple && S.obsTriple.length) {
      ctx.strokeStyle = C.obs; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.2;
      ctx.beginPath();
      const m = S.obsTriple.length;
      for (let i = 0; i < m; i++) {
        const y = padT + plotH - (i + 0.5) * plotH / m;
        const x = t2x(S.obsTriple[i][1]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    }

    // hover 高亮（#0 底部：请求带 [i, i+1) 的屏幕 y = 底边 − (i+1)·带宽）
    if (hoverRow >= 0 && hoverRow < n) {
      ctx.fillStyle = 'rgba(255, 213, 79, 0.35)';
      const y = padT + plotH - (hoverRow + 1) * plotH / n;
      ctx.fillRect(padL, y, plotW, Math.max(2, plotH / n));
    }

    // 轴（与 aisbench 原图一致：X = Relative Time (s)，Y = Request Index，#0 在底部）
    ctx.font = '11px system-ui, "Microsoft YaHei", sans-serif';
    ctx.fillStyle = C.axis; ctx.strokeStyle = '#b6bace'; ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
    // Y 轴：水平网格线 + 数值刻度（0 底部 → n 顶部）
    ctx.textAlign = 'right';
    for (const tk of VPC.niceTicks(0, n, 4)) {
      if (tk !== Math.round(tk)) continue;      // 小数据集：跳过小数刻度
      const y = padT + plotH - tk / n * plotH;
      ctx.strokeStyle = 'rgba(176, 186, 206, 0.35)';
      ctx.beginPath(); ctx.moveTo(padL, Math.round(y) + 0.5); ctx.lineTo(padL + plotW, Math.round(y) + 0.5); ctx.stroke();
      ctx.fillStyle = '#d3d6dc';
      ctx.fillRect(padL - 4, y - 0.5, 4, 1);
      ctx.fillStyle = C.axis;
      ctx.fillText(fmtInt(tk), padL - 8, y + 3.5);
    }
    // X 轴：时间刻度 + 标题
    ctx.textAlign = 'center';
    for (const tk of VPC.niceTicks(gv.t0, gv.t1, 8)) {
      const x = t2x(tk);
      if (x < padL || x > padL + plotW) continue;
      ctx.fillStyle = '#d3d6dc';
      ctx.fillRect(x - 0.5, padT + plotH - 4, 1, 4);
      ctx.fillStyle = C.axis;
      ctx.fillText(VPC.fmtT(tk), x, padT + plotH + 14);
    }
    ctx.fillStyle = C.axis; ctx.textAlign = 'center';
    ctx.fillText('Relative Time (s)', padL + plotW / 2, h - 5);
    // Y 轴标题（旋转）
    ctx.save();
    ctx.translate(12, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Request Index', 0, 0);
    ctx.restore();
    $('ganttHint').textContent = (n <= plotH ? '' : `聚合显示 ${fmtInt(n)} 个请求 · `) +
      '滚轮缩放 · 拖拽平移 · 双击复位 · 悬停查看';
  }

  // 直接模式：每请求一行（#0 在底部，向上增大——与 aisbench 原图一致）
  function drawGanttDirect(ctx, reqs, L) {
    const rowH = L.plotH / reqs.length;
    for (let i = 0; i < reqs.length; i++) {
      const r = reqs[i];
      const y = L.padT + L.plotH - (i + 1) * rowH;
      const rh = Math.max(0.8, rowH - (rowH > 2.5 ? 1 : 0.2));
      for (const ph of r.phases) {
        const b = ph[1] == null ? L.endT : ph[1];
        const x0 = Math.max(L.padL, L.t2x(ph[0]));
        const x1 = Math.min(L.padL + L.plotW, L.t2x(b));
        if (x1 <= L.padL || x0 >= L.padL + L.plotW) continue;
        ctx.fillStyle = ph[2] === 0 ? C.wait : (ph[2] === 1 ? C.prefill : C.decode);
        ctx.fillRect(x0, y, Math.max(0.5, x1 - x0), rh);
      }
      if (r.preemptTs.length) {
        ctx.fillStyle = C.preempt;
        for (const tp of r.preemptTs) {
          const x = L.t2x(tp);
          if (x >= L.padL && x <= L.padL + L.plotW) ctx.fillRect(x - 0.6, y - 1, 1.4, rh + 2);
        }
      }
    }
  }

  // 聚合模式：每屏幕像素行 = 一组请求，逐像素统计主导状态
  function drawGanttAgg(ctx, reqs, L) {
    const n = reqs.length;
    const cache = ganttCache;
    if (!(cache && cache.ver === S.dataVer && cache.t0 === gv.t0 && cache.t1 === gv.t1 &&
          cache.w === L.plotW && cache.h === L.plotH)) {
      const oc = (cache && cache.w === L.plotW && cache.h === L.plotH) ? cache.canvas : document.createElement('canvas');
      oc.width = L.plotW; oc.height = L.plotH;
      const octx = oc.getContext('2d');
      const img = octx.createImageData(L.plotW, L.plotH);
      const data = img.data;
      const W = L.plotW, H = L.plotH;
      const span = gv.t1 - gv.t0;
      const COLS = [[200, 204, 212], [225, 87, 89], [78, 121, 167]];  // wait/prefill/decode
      const PRE = [160, 44, 46], BG = [250, 251, 252];
      const cnt = [new Float32Array(W), new Float32Array(W), new Float32Array(W)];
      const pcol = new Uint16Array(W);
      for (let y = 0; y < H; y++) {
        // 屏幕像素行 y（0=顶）→ 自底向上的像素行 yy（0=底）：请求带 [yy, yy+1)
        const yy = H - 1 - y;
        const i0 = Math.floor(yy * n / H), i1 = Math.min(n, Math.floor((yy + 1) * n / H));
        cnt[0].fill(0); cnt[1].fill(0); cnt[2].fill(0); pcol.fill(0);
        for (let i = i0; i < i1; i++) {
          const r = reqs[i];
          for (const ph of r.phases) {
            const b = ph[1] == null ? L.endT : ph[1];
            let xa = Math.floor((ph[0] - gv.t0) / span * W);
            let xb = Math.ceil((b - gv.t0) / span * W);
            if (xb < 0 || xa >= W) continue;
            xa = Math.max(0, xa); xb = Math.min(W, xb);
            const c = cnt[ph[2]];
            for (let x = xa; x < xb; x++) c[x]++;
          }
          for (const tp of r.preemptTs) {
            const x = Math.floor((tp - gv.t0) / span * W);
            if (x >= 0 && x < W) pcol[x]++;
          }
        }
        const rowOff = y * W * 4;
        for (let x = 0; x < W; x++) {
          const c0 = cnt[0][x], c1 = cnt[1][x], c2 = cnt[2][x];
          const tot = c0 + c1 + c2;
          const o = rowOff + x * 4;
          if (pcol[x]) { data[o] = PRE[0]; data[o + 1] = PRE[1]; data[o + 2] = PRE[2]; data[o + 3] = 255; continue; }
          if (!tot) { data[o] = BG[0]; data[o + 1] = BG[1]; data[o + 2] = BG[2]; data[o + 3] = 255; continue; }
          let k = 0, dom = c0;
          if (c1 > dom) { k = 1; dom = c1; }
          if (c2 > dom) { k = 2; dom = c2; }
          const a = Math.max(0.35, dom / tot);
          const col = COLS[k];
          data[o] = BG[0] + (col[0] - BG[0]) * a;
          data[o + 1] = BG[1] + (col[1] - BG[1]) * a;
          data[o + 2] = BG[2] + (col[2] - BG[2]) * a;
          data[o + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ganttCache = { ver: S.dataVer, t0: gv.t0, t1: gv.t1, w: L.plotW, h: L.plotH, canvas: oc };
    }
    ctx.drawImage(ganttCache.canvas, L.padL, L.padT);
  }

  // ---- Gantt 交互 ----
  function bindGantt() {
    const canvas = gantt();
    canvas.addEventListener('wheel', e => {
      if (!S.sim || !gLayout) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const f = Math.max(0, Math.min(1, (mx - gLayout.padL) / gLayout.plotW));
      const tAt = gv.t0 + f * (gv.t1 - gv.t0);
      const k = Math.exp(e.deltaY * 0.0015);
      let nt0 = tAt - (tAt - gv.t0) * k, nt1 = tAt + (gv.t1 - tAt) * k;
      const full = S.sim.metrics.simDur;
      const minSpan = Math.max(0.02, full / 2e5);
      if (nt1 - nt0 < minSpan) { const c = (nt0 + nt1) / 2; nt0 = c - minSpan / 2; nt1 = c + minSpan / 2; }
      nt0 = Math.max(-full * 0.02, nt0); nt1 = Math.min(full * 1.05, nt1);
      if (nt1 - nt0 < minSpan * 0.99) return;
      gv = { t0: nt0, t1: nt1 };
      scheduleGantt();
    }, { passive: false });

    let drag = null;
    canvas.addEventListener('mousedown', e => {
      if (!S.sim || !gLayout) return;
      drag = { x: e.clientX, t0: gv.t0, t1: gv.t1 };
      e.preventDefault();
    });
    window.addEventListener('mousemove', e => {
      if (drag) {
        const dx = e.clientX - drag.x;
        const dt = -dx / gLayout.plotW * (drag.t1 - drag.t0);
        gv = { t0: drag.t0 + dt, t1: drag.t1 + dt };
        hideTooltip();
        scheduleGantt();
      }
    });
    window.addEventListener('mouseup', () => { drag = null; });
    canvas.addEventListener('dblclick', () => { ganttFit(); scheduleGantt(); });

    canvas.addEventListener('mousemove', e => {
      if (!S.sim || !gLayout || drag) return;
      const rect = canvas.getBoundingClientRect();
      const my = e.clientY - rect.top;
      const { padT, plotH } = gLayout;
      if (my < padT || my > padT + plotH) { hoverRow = -1; hideTooltip(); scheduleGantt(); return; }
      const n = S.sim.reqs.length;
      const fUp = 1 - (my - padT) / plotH;            // 自底向上比例（#0 在底部）
      hoverRow = Math.min(n - 1, Math.max(0, Math.floor(fUp * n)));
      showGanttTooltip(e.clientX, e.clientY, my);
      scheduleGantt();
    });
    canvas.addEventListener('mouseleave', () => { hoverRow = -1; hideTooltip(); scheduleGantt(); });
  }

  function showGanttTooltip(cx, cy, my) {
    const reqs = S.sim.reqs, n = reqs.length;
    const direct = n <= gLayout.plotH;
    let html;
    if (direct) {
      const r = reqs[hoverRow];
      const ttft = r.firstT != null ? f2(r.firstT - r.arrival) + 's' : '—';
      const tpot = (r.firstT != null && r.output >= 2) ? Math.round((r.endT - r.firstT) / (r.output - 1) * 1000) + 'ms' : '—';
      const ph = r.phases.map(p => {
        const b = p[1] == null ? S.sim.metrics.simDur : p[1];
        const nm = ['等待', 'Prefill', 'Decode'][p[2]];
        return `${nm} ${VPC.fmtT(b - p[0])}`;
      }).join(' → ');
      html = `<b>请求 #${fmtInt(hoverRow)}</b><br>到达 ${f2(r.arrival)}s · ISL ${fmtInt(r.isl)} · OSL ${fmtInt(r.osl)}（假设）<br>` +
        `TTFT ${ttft} · TPOT ${tpot} · 输出 ${fmtInt(r.output)} tok<br>` +
        `抢占 ${r.preempts} 次 · ${r.finish ? '完成 ' + f2(r.endT) + 's' + (r.finish === 'length' ? '（长度截断）' : '') : '未完成'}<br>${ph}`;
    } else {
      // 光标像素行（顶起）→ 自底向上行号 yy → 请求区间，与 drawGanttAgg 的映射一致
      const H = gLayout.plotH;
      const py = Math.min(H - 1, Math.max(0, Math.floor(my - gLayout.padT)));
      const yy = H - 1 - py;
      const perRow = n / H;
      const i0 = Math.floor(yy * n / H);
      const i1 = Math.min(n, Math.floor((yy + 1) * n / H));
      let done = 0, pre = 0, ttftSum = 0, ttftN = 0;
      for (let i = i0; i < i1; i++) {
        const r = reqs[i];
        if (r.finish) done++;
        pre += r.preempts;
        if (r.firstT != null) { ttftSum += r.firstT - r.arrival; ttftN++; }
      }
      html = `<b>请求 #${fmtInt(i0)}–#${fmtInt(i1 - 1)}</b>（${fmtInt(i1 - i0)} 个，每像素行 ≈ ${perRow.toFixed(1)} 个）<br>` +
        `完成 ${fmtInt(done)}/${fmtInt(i1 - i0)} · 抢占 ${fmtInt(pre)} 次<br>` +
        (ttftN ? `平均 TTFT ${f2(ttftSum / ttftN)}s（观测区间 ${f2(S.cal.obsTtft.p50)}–${f2(S.cal.obsTtft.p90)}s）` : '');
    }
    showTooltip(cx, cy, html);
  }

  function showTooltip(cx, cy, html) {
    const el = $('tooltip');
    el.innerHTML = html;
    el.style.display = 'block';
    const vw = window.innerWidth, vh = window.innerHeight;
    const r = el.getBoundingClientRect();
    let x = cx + 14, y = cy + 14;
    if (x + r.width > vw - 8) x = cx - r.width - 14;
    if (y + r.height > vh - 8) y = cy - r.height - 14;
    el.style.left = x + 'px'; el.style.top = y + 'px';
  }
  function hideTooltip() { $('tooltip').style.display = 'none'; }

  // =====================================================================
  // 并发 / Token / KV / 直方图
  // =====================================================================
  function bucketize(steps, maxN) {
    if (steps.length <= maxN) return steps;
    const k = Math.ceil(steps.length / maxN), out = [];
    for (let i = 0; i < steps.length; i += k) {
      const e = { t: steps[i].t, nTok: 0, nPre: 0, nDec: 0, run: 0, wait: 0, inflight: 0, free: Infinity, preempt: 0 };
      for (let j = i; j < Math.min(i + k, steps.length); j++) {
        const s = steps[j];
        if (s.nTok > e.nTok) e.nTok = s.nTok;
        if (s.nPre > e.nPre) e.nPre = s.nPre;
        if (s.run > e.run) e.run = s.run;
        if (s.wait > e.wait) e.wait = s.wait;
        if ((s.inflight || 0) > e.inflight) e.inflight = s.inflight;
        if (s.free < e.free) e.free = s.free;
        e.preempt |= s.preempt;
      }
      e.nDec = e.nTok - e.nPre;
      out.push(e);
    }
    return out;
  }
  function thinPts(pts, maxN) {
    if (pts.length <= maxN) return pts;
    const k = Math.ceil(pts.length / maxN), out = [];
    for (let i = 0; i < pts.length; i += k) out.push(pts[i]);
    if (out[out.length - 1] !== pts[pts.length - 1]) out.push(pts[pts.length - 1]);
    return out;
  }

  function renderConc() {
    const m = S.sim.metrics;
    const tMax = Math.max(m.simDur, S.cal.obsSpan) * 1.01;
    const steps = bucketize(S.sim.steps, 900);
    // 在途（客户端）= 已发出未完成 —— 与观测曲线同口径：闭环下以用户配置的
    // Max Concurrency 为上界，不随 max-num-seqs 变化（mns 限制的是服务端 RUNNING，
    // 多出请求堆在 WAITING 队列 → 体现在 TTFT/E2E 恶化，而非客户端并发下降）
    const infPts = steps.map(s => [s.t, s.inflight || 0]);
    const runPts = steps.map(s => [s.t, s.run]);
    const waitPts = steps.map(s => [s.t, s.wait]);
    const series = [
      { pts: waitPts, color: '#b8bdc4', width: 1, label: '等待(服务端)', labelY: Math.max.apply(null, waitPts.map(p => p[1])) },
      { pts: runPts, color: '#9dc3e6', width: 1.2, label: '运行(≤mns)', labelY: Math.max.apply(null, runPts.map(p => p[1])) },
      { pts: infPts, color: C.decode, width: 1.8, label: '在途(客户端)', labelY: Math.max.apply(null, infPts.map(p => p[1])) },
    ];
    if ($('showObs').checked && S.ds.conc && S.ds.conc.length) {
      const oc = thinPts(S.ds.conc, 900);
      series.push({ pts: oc, color: C.obs, dash: true, width: 1.3, label: '观测', labelY: Math.max.apply(null, oc.map(p => p[1])) });
    }
    if (S.baseline && $('showBase').checked) {
      series.push({ pts: S.baseline.concRun, color: '#4a4d52', dash: true, width: 1.1, label: '基线', labelY: Math.max.apply(null, S.baseline.concRun.map(p => p[1])) });
    }
    VPC.drawConc($('conc'), series, tMax);
  }

  function renderTokens() {
    const m = S.sim.metrics;
    const tMax = Math.max(m.simDur, S.cal.obsSpan) * 1.01;
    VPC.drawTokens($('tokens'), bucketize(S.sim.steps, 900), S.params.mnbt, tMax);
  }

  function renderKv() {
    const m = S.sim.metrics;
    const tMax = Math.max(m.simDur, S.cal.obsSpan) * 1.01;
    const preTs = [];
    for (const s of S.sim.steps) if (s.preempt) preTs.push(s.t);
    VPC.drawKv($('kv'), bucketize(S.sim.steps, 900), Math.floor(S.params.kvTokens / S.params.blockSize), tMax, preTs);
  }

  function renderHists() {
    const ttftSim = [], tpotSim = [];
    for (const r of S.sim.reqs) {
      if (r.firstT != null && r.finish) {
        ttftSim.push(r.firstT - r.arrival);
        if (r.output >= 2) tpotSim.push((r.endT - r.firstT) / (r.output - 1));
      }
    }
    const ttftObs = $('showObs').checked ? S.ds.requests.map(r => r[1]) : null;
    VPC.drawHist($('histTtft'), ttftSim, ttftObs, { log: true, bins: 36, xLabel: 'TTFT（对数刻度）' });
    VPC.drawHist($('histTpot'), tpotSim, null, { bins: 36, xLabel: 'TPOT' });
  }

  // =====================================================================
  // 基线
  // =====================================================================
  function paramsLabel(p) {
    return `mnbt=${fmtInt(p.mnbt)} · mns=${fmtInt(p.mns)} · mml=${fmtInt(p.mml)} · kv=${fmtInt(p.kvTokens)}` +
      (p.policy !== 'fcfs' ? ` · ${p.policy.toUpperCase()}` : '') + (!p.chunked ? ' · 非切块' : '') +
      (p.mode === 'rate' ? ` · rate=${(+p.rate).toFixed(2)}/s` : (p.mode === 'open' ? ' · 开环' : (p.clientC !== (S.cal && S.cal.C0) ? ` · c=${fmtInt(p.clientC)}` : '')));
  }
  function bindBase() {
    $('btnBase').addEventListener('click', () => {
      if (!S.sim) return;
      const steps = bucketize(S.sim.steps, 900);
      S.baseline = { params: Object.assign({}, S.params), metrics: S.sim.metrics, concRun: steps.map(s => [s.t, s.inflight || 0]), label: paramsLabel(S.params) };
      $('baseInfo').textContent = '当前基线: ' + S.baseline.label;
      renderAll();
    });
    $('btnClearBase').addEventListener('click', () => {
      S.baseline = null;
      $('baseInfo').textContent = '';
      renderAll();
    });
  }

  // =====================================================================
  // 导入
  // =====================================================================
  // 导入成功 → 该框显示「已导入：文件名」标记与 ✕ 清除按钮
  function markImported(zone, name) {
    const tag = $('dzFile' + zone), btn = $('clear' + zone);
    if (tag) { tag.textContent = '已导入：' + name; tag.hidden = false; }
    if (btn) btn.hidden = false;
  }
  function unmarkImported(zone) {
    const tag = $('dzFile' + zone), btn = $('clear' + zone);
    if (tag) tag.hidden = true;
    if (btn) btn.hidden = true;
  }

  function setupDrop(dropEl, fileEl, handler) {
    if (!dropEl || !fileEl) return;
    dropEl.addEventListener('click', () => fileEl.click());
    const dispatch = fl => handler(fileEl.multiple ? Array.from(fl) : fl[0]);
    fileEl.addEventListener('change', () => { if (fileEl.files.length) dispatch(fileEl.files); fileEl.value = ''; });
    ['dragover', 'dragenter'].forEach(ev => dropEl.addEventListener(ev, e => { e.preventDefault(); dropEl.classList.add('over'); }));
    ['dragleave', 'drop'].forEach(ev => dropEl.addEventListener(ev, e => { e.preventDefault(); dropEl.classList.remove('over'); }));
    dropEl.addEventListener('drop', e => {
      const fs = e.dataTransfer.files;
      if (fs && fs.length) dispatch(fs);
    });
  }

  function setPair(numId, rngId, v) {
    $(numId).value = v;
    $(rngId).value = v;
  }
  function applyLogParams(f, role) {
    if (f.mnbt != null) setPair('p_mnbt', 'p_mnbt_r', f.mnbt);
    if (f.mns != null) setPair('p_mns', 'p_mns_r', f.mns);
    if (f.mml != null) setPair('p_mml', 'p_mml_r', f.mml);
    if (f.kvTokens != null) $('p_kv').value = f.kvTokens;
    if (f.blockSize != null) $('p_bs').value = f.blockSize;
    if (f.longTh != null) $('p_longTh').value = f.longTh;
    if (f.chunked != null) $('p_chunked').checked = f.chunked;
    if (f.prefixCaching != null) $('p_prefix').checked = f.prefixCaching;
    const pPar = parFromFound(f, 'P');
    const dPar = parFromFound(f, 'D');
    if (S.pdMode !== 'disagg') {
      setParFields('p', pPar);
      setParFields('d', pPar);
    } else if (role === 'P') {
      setParFields('p', pPar);
      if (f.dParallel && !S.logFound.D) setParFields('d', dPar);
    } else if (role === 'D') {
      setParFields('d', dPar);
      if (f.pParallel && !S.logFound.P) setParFields('p', pPar);
    } else {
      setParFields('p', pPar);
      setParFields('d', dPar);
    }
    const hasAny = f.mnbt != null || f.mns != null || f.mml != null || f.kvTokens != null ||
      f.blockSize != null || f.prefixCaching != null ||
      f.dp != null || f.tp != null || f.pp != null || f.ep != null ||
      (f.pParallel && Object.keys(f.pParallel).length) ||
      (f.dParallel && Object.keys(f.dParallel).length) ||
      (f.p && (f.p.dp != null || f.p.tp != null)) ||
      (f.d && (f.d.dp != null || f.d.tp != null));
    if (hasAny) {
      const prev = S.logBase || {};
      let nextP = prev.p, nextD = prev.d;
      if (S.pdMode !== 'disagg') {
        nextP = pPar; nextD = pPar;
      } else if (role === 'P') {
        nextP = pPar;
        if (f.dParallel && !S.logFound.D) nextD = dPar;
      } else if (role === 'D') {
        nextD = dPar;
        if (f.pParallel && !S.logFound.P) nextP = pPar;
      } else {
        nextP = pPar; nextD = dPar;
      }
      S.logBase = {
        mnbt: f.mnbt != null ? f.mnbt : prev.mnbt,
        mns: f.mns != null ? f.mns : prev.mns,
        mml: f.mml != null ? f.mml : prev.mml,
        kvTokens: f.kvTokens != null ? f.kvTokens : prev.kvTokens,
        blockSize: f.blockSize != null ? f.blockSize : prev.blockSize,
        prefixCaching: f.prefixCaching != null ? f.prefixCaching : prev.prefixCaching,
        p: nextP,
        d: nextD,
      };
    }
  }

  function fmtPar(par) {
    if (!par) return '';
    return 'DP' + (par.dp || 1) + ' · TP' + (par.tp || 1) + ' · PP' + (par.pp || 1) + ' · EP' + (par.ep || 1);
  }

  function summarizeLog(found, stats, fname, role) {
    const keys = Object.keys(found || {});
    const rows = [];
    const roleLb = role === 'P' ? 'P 节点' : (role === 'D' ? 'D 节点' : 'PD混部');
    rows.push(['部署形态', roleLb + (found.pdHint === 'disagg' && role !== 'P' && role !== 'D' ? '（日志含 PD 分离线索）' : '')]);
    if (found.model) rows.push(['模型', found.model]);
    if (found.kvRole) rows.push(['KV 角色', found.kvRole === 'producer' ? 'kv_producer（P）' : 'kv_consumer（D）']);
    const pPar = parFromFound(found, 'P');
    const dPar = parFromFound(found, 'D');
    if (S.pdMode === 'disagg') {
      rows.push(['P 并行', fmtPar(pPar)]);
      rows.push(['D 并行', fmtPar(dPar)]);
    } else {
      rows.push(['并行策略', fmtPar(pPar)]);
    }
    if (found.nnodes) rows.push(['节点数', String(found.nnodes)]);
    if (found.quantization) rows.push(['量化', found.quantization]);
    const defs = [
      ['mnbt', 'max-num-batched-tokens'], ['mns', 'max-num-seqs'], ['mml', 'max-model-len'],
      ['kvTokens', 'KV cache (tokens)'], ['blockSize', 'block-size'],
      ['longTh', 'long-prefill-threshold'], ['maxPP', 'max-num-partial-prefills'],
      ['chunked', 'chunked prefill'], ['prefixCaching', 'prefix-caching'],
      ['gpuMemUtil', 'gpu-memory-utilization'], ['maxConc', '最大并发 / 256 tok'],
    ];
    for (const [k, lb] of defs) {
      if (found[k] == null) continue;
      const v = typeof found[k] === 'boolean' ? (found[k] ? '开启' : '关闭')
        : (k === 'gpuMemUtil' || k === 'maxConc' ? found[k] : fmtInt(found[k]));
      rows.push([lb, v]);
    }
    if (stats) rows.push(['日志峰值 Running / Waiting', stats.maxRunning + ' / ' + stats.maxWaiting]);
    const zone = role === 'P' ? 'LogP' : (role === 'D' ? 'LogD' : 'Log');
    markImported(zone, fname);
    const sum = $('logSummary');
    if (sum) {
      sum.innerHTML = '<b>' + escapeHtml(fname) + '</b>：' + roleLb + '识别 ' + keys.length + ' 项参数，已填入左侧面板<br>' +
        rows.map(r => `<span class="lg"><i>${r[0]}</i>${escapeHtml(String(r[1]))}</span>`).join('');
    }
  }

  function ingestParsedLog(found, stats, fname, role) {
    const keys = Object.keys(found || {});
    if (!keys.length) return false;
    const slot = role === 'P' || role === 'D' ? role : 'mixed';
    applyLogParams(found, slot === 'mixed' ? 'mixed' : slot);
    S.logFound[slot] = { found: found, stats: stats, name: fname };
    summarizeLog(found, stats, fname, slot === 'mixed' ? 'mixed' : slot);
    scheduleSim(0);
    return true;
  }

  function ingestParsedPlot(parsed, filename, fromGroup = false) {
    const ds = { name: filename, requests: parsed.requests, conc: parsed.conc || [] };
    S.groupPlot = fromGroup;
    $('datasetName').textContent = filename;
    loadDataset(ds);
    markImported('Plot', filename);
    $('logSummary').textContent = filename + ' · ' + fmtInt(ds.requests.length) + ' 个请求';
    setSchedWaiting(false);
  }

  function bindLogFile(dropId, fileId, role) {
    if (!$(dropId) || !$(fileId)) return;
    setupDrop($(dropId), $(fileId), f => {
      const rd = new FileReader();
      rd.onload = () => {
        try {
          const { found, stats } = VPP.parseServiceLog(rd.result);
          if (!ingestParsedLog(found, stats, f.name, role)) {
            $('logSummary').innerHTML = '<span class="err">未识别到服务化参数（需要包含 max_num_batched_tokens 等行的 vllm / vllm-ascend 启动日志）</span>';
          }
        } catch (err) {
          $('logSummary').innerHTML = '<span class="err">' + escapeHtml(err.message) + '</span>';
        }
      };
      rd.readAsText(f);
    });
  }

  function bindImport() {
    if (!$('dropLog')) return;
    bindLogFile('dropLog', 'fileLog', 'mixed');
    bindLogFile('dropLogP', 'fileLogP', 'P');
    bindLogFile('dropLogD', 'fileLogD', 'D');

    setupDrop($('dropPlot'), $('filePlot'), f => {
      if (/\.(png|jpe?g|gif|bmp|webp|svg)$/i.test(f.name) || /^image\//.test(f.type)) {
        $('logSummary').innerHTML = '<span class="err">' + escapeHtml(f.name) +
          '：请求分布图需要 aisbench 导出的 Plotly <b>HTML</b> 文件（图片无法解析每请求数据）—— 请导出 .html 后导入</span>';
        return;
      }
      const rd = new FileReader();
      rd.onload = () => {
        let r;
        try { r = VPP.parseAisbenchHtml(rd.result); }
        catch (err) {
          $('logSummary').innerHTML = '<span class="err">' + escapeHtml(f.name) + '：' + escapeHtml(err.message) + '</span>';
          return;
        }
        ingestParsedPlot(r, f.name);
      };
      rd.readAsText(f);
    });

    setupDrop($('dropStats'), $('fileStats'), f => {
      if (/\.(png|jpe?g|gif|bmp|webp|svg)$/i.test(f.name) || /^image\//.test(f.type)) {
        $('logSummary').innerHTML = '<span class="err">' + escapeHtml(f.name) +
          '：图片格式无法提取数值数据（纯前端离线、无 OCR）—— 请把 aisbench 结果保存为文本（.log / .md / .txt，' +
          '打屏 box 表 / 汇总表 / markdown 表格或 "TTFT mean=…" 键值行）后导入</span>';
        return;
      }
      const rd = new FileReader();
      rd.onload = () => {
        const st = VPP.parseAisbenchText(rd.result);
        if (!st) {
          $('logSummary').innerHTML = '<span class="err">' + escapeHtml(f.name) +
            '：未识别到 aisbench 实测统计 —— 支持四种形态：aisbench.log 打屏（│ E2EL │ total │ 158312.51 ms │…box 表）、' +
            'aisbench 汇总表（| Average | 75356.9 | …）、markdown 表格（| TTFT(s) | 0.76 | …）或键值行（TTFT mean=0.76 p50=0.72 …）</span>';
          return;
        }
        applyObsStats(st, f.name);
      };
      rd.readAsText(f);
    });
  }

  function rebuildLogBaseFromFound() {
    S.logBase = null;
    if (S.pdMode === 'disagg') {
      if (S.logFound.P) applyLogParams(S.logFound.P.found, 'P');
      if (S.logFound.D) applyLogParams(S.logFound.D.found, 'D');
    } else if (S.logFound.mixed) {
      applyLogParams(S.logFound.mixed.found, 'mixed');
    }
    if (!S.logFound.mixed && !S.logFound.P && !S.logFound.D) {
      resetServiceParams();
      resetAdvancedParams();
    }
  }

  function clearLogState(role) {
    if (!role || role === 'mixed') {
      if (!S.logBase && !S.logFound.mixed && !S.logFound.P && !S.logFound.D) {
        unmarkImported('Log'); unmarkImported('LogP'); unmarkImported('LogD');
        return;
      }
      S.logFound = { mixed: null, P: null, D: null };
      S.logBase = null;
      resetServiceParams();
      resetAdvancedParams();
      unmarkImported('Log'); unmarkImported('LogP'); unmarkImported('LogD');
      const sum = $('logSummary');
      if (sum) sum.innerHTML = '已清除服务化日志导入 —— 参数基准失效，服务化参数回到建议值';
      scheduleSim(0);
      return;
    }
    S.logFound[role] = null;
    unmarkImported(role === 'P' ? 'LogP' : 'LogD');
    if (!S.logFound.P && !S.logFound.D && !S.logFound.mixed) {
      S.logBase = null;
      resetServiceParams();
      resetAdvancedParams();
      const sum = $('logSummary');
      if (sum) sum.innerHTML = '已清除 P/D 节点日志 —— 参数基准失效，服务化参数回到建议值';
    } else {
      rebuildLogBaseFromFound();
      const sum = $('logSummary');
      if (sum) sum.innerHTML = '已清除 ' + (role === 'P' ? 'P 节点' : 'D 节点') + '日志';
    }
    scheduleSim(0);
  }

  function clearPlotState() {
    S.ds = null;
    S.cal = null;
    S.sim = null;
    S.baseline = null;
    S.obsTriple = null;
    S.groupPlot = false;
    $('datasetName').textContent = '';
    $('dsInfo').textContent = '';
    $('baseInfo').textContent = '';
    $('logSummary').textContent = '';
    unmarkImported('Plot');
    setSchedWaiting(true);
  }

  function clearStatsState() {
    if (!S.obsStats) { unmarkImported('Stats'); return; }
    const an = S.obsStats.anchored || {};
    if (an.tpot) $('w_tpot').value = '';
    if (an.isl) $('p_isl').value = '3500';
    if (an.osl) $('p_osl').value = '';
    if (an.rate && S.cal) setRateField(S.cal);
    if (an.conc && S.cal) $('p_clientC').value = S.cal.C0;
    if (an.reqnum) $('p_reqnum').value = '';
    S.obsStats = null;
    renderStatsPanel();
    unmarkImported('Stats');
    const back = [];
    if (an.tpot) back.push('TPOT 锚回自动');
    if (an.isl) back.push('ISL 回 3500');
    if (an.osl) back.push('OSL 回自动');
    if (an.rate) back.push('Request Rate 回数据集 λ');
    if (an.conc) back.push('Concurrency 回观测 C0');
    if (an.reqnum) back.push('Request Num 回全部');
    const sum = $('logSummary');
    if (sum) {
      sum.innerHTML = '已清除 aisbench 实测结果导入' +
        (back.length ? ' —— ' + back.join(' · ') : '') + '（「aisbench 测试结果」面板回占位）';
    }
    if (an.tpot || an.isl || an.osl || an.rate || an.conc || an.reqnum) scheduleRecal(0);
  }

  function bindImportClear() {
    const cl = $('clearLog');
    if (cl) cl.addEventListener('click', e => { e.stopPropagation(); clearLogState('mixed'); });
    const clp = $('clearLogP');
    if (clp) clp.addEventListener('click', e => { e.stopPropagation(); clearLogState('P'); });
    const cld = $('clearLogD');
    if (cld) cld.addEventListener('click', e => { e.stopPropagation(); clearLogState('D'); });
    const cp = $('clearPlot');
    if (cp) cp.addEventListener('click', e => { e.stopPropagation(); clearPlotState(); });
    const cs = $('clearStats');
    if (cs) cs.addEventListener('click', e => { e.stopPropagation(); clearStatsState(); });
  }

  function applyObsStats(st, fname) {
    S.obsStats = { data: st, name: fname, anchored: {} };
    const parts = [];
    if (st.n != null) parts.push(['请求', fmtInt(st.n)]);
    if (st.common && st.common.dur != null)
      parts.push(['压测时长', st.common.dur > 10000 ? f2(st.common.dur / 1000) + ' s' : f2(st.common.dur) + ' ms']);
    [['ttft', 'TTFT'], ['tpot', 'TPOT'], ['itl', 'ITL'], ['e2e', 'E2E'], ['decode', 'Decode'],
     ['isl', 'Input Tokens'], ['osl', 'Output Tokens']].forEach(pair => {
      const s = st[pair[0]];
      if (s && s.mean != null) parts.push([pair[1] + ' 均值', +(+s.mean).toFixed(2) + (s.unit ? ' ' + s.unit : '')]);
    });
    if (st.throughput != null) parts.push(['吞吐', f2(st.throughput) + ' tok/s']);
    const anch = [];
    if (st.tpot && st.tpot.mean != null) {
      $('w_tpot').value = Math.round(st.tpot.mean * (st.tpot.unit === 's' ? 1000 : 1));
      S.obsStats.anchored.tpot = true;
      anch.push('TPOT=' + $('w_tpot').value + 'ms');
    }
    if (st.isl && st.isl.mean != null) {
      const v = Math.max(16, Math.round(st.isl.mean));
      $('p_isl').value = v;
      S.obsStats.anchored.isl = true;
      anch.push('ISL=' + fmtInt(v));
    }
    if (st.osl && st.osl.mean != null) {
      const v = Math.max(1, Math.round(st.osl.mean));
      $('p_osl').value = v;
      S.obsStats.anchored.osl = true;
      anch.push('OSL=' + fmtInt(v));
    }
    if (st.requestRate != null && isFinite(st.requestRate) && st.requestRate >= 0) {
      const rr = +st.requestRate.toFixed(4);
      $('p_rate').value = String(rr);
      const er = $('p_rate_r');
      if (er && rr > 0) {
        if (rr > (parseFloat(er.max) || 0)) er.max = String(Math.ceil(rr * 2 * 10) / 10);
        er.value = String(rr);
      }
      S.obsStats.anchored.rate = true;
      anch.push('Rate=' + rr + (rr === 0 ? '（闭环不限速）' : ' req/s'));
    }
    const mc = st.common && st.common.maxConc;
    if (mc != null && mc > 0) {
      const v = Math.round(mc);
      $('p_clientC').value = v;
      S.obsStats.anchored.conc = true;
      anch.push('Concurrency=' + fmtInt(v));
    }
    const nObs = st.common && st.common.n != null ? st.common.n : st.n;
    if (nObs != null && nObs > 0) {
      const v = Math.round(nObs);
      $('p_reqnum').value = v;
      S.obsStats.anchored.reqnum = true;
      anch.push('ReqNum=' + fmtInt(v));
    }
    renderStatsPanel();
    markImported('Stats', fname);
    const sum = $('logSummary');
    if (sum) {
      sum.innerHTML = '<b>' + escapeHtml(fname) + '</b>：识别 aisbench 实测统计，已加入「aisbench 测试结果」面板' +
        (anch.length ? '，并按实测锚定 <b>' + anch.join(' · ') + '</b>' : '') + '<br>' +
        parts.map(p => `<span class="lg"><i>${p[0]}</i>${escapeHtml(String(p[1]))}</span>`).join('');
    }
    if (anch.length) scheduleRecal(0);
  }
  function escapeHtml(s) { return s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  function setSchedWaiting(on) {
    const charts = $('charts');
    if (charts) charts.classList.toggle('is-waiting', !!on);
    const empty = $('schedEmpty');
    if (empty) empty.hidden = !on;
    renderPrecision();
  }

  function loadInitialData() {
    const status = $('inputStatus');
    const messages = [
      initial.name && '数据组 · ' + initial.name,
      ...initial.warnings,
    ].filter(Boolean);
    status.textContent = messages.join(' · ');
    status.hidden = !messages.length;
    if (initial.plot) ingestParsedPlot(initial.plot, initial.plot.name, true);
    const logs = [
      [initial.log, 'mixed'], [initial.logP, 'P'], [initial.logD, 'D'],
    ];
    for (const [log, role] of logs) {
      if (log) ingestParsedLog(log.found, log.stats, log.name, role);
    }
    if (initial.stats) applyObsStats(initial.stats.data, initial.stats.name);
  }

  function bindPair(numId, rngId) {
    $(numId).addEventListener('input', () => {
      const v = parseFloat($(numId).value);
      if (isFinite(v)) $(rngId).value = v;
      scheduleSim();
    });
    $(rngId).addEventListener('input', () => { $(numId).value = $(rngId).value; scheduleSim(); });
  }

  function syncRowVisibility() {
    $('row_srf').hidden = $('p_policy').value !== 'srf';
    $('row_prefixHit').hidden = !$('p_prefix').checked;
  }

  function bindPanel() {
    bindPair('p_mnbt', 'p_mnbt_r');
    bindPair('p_mns', 'p_mns_r');
    bindPair('p_mml', 'p_mml_r');
    bindPair('p_rate', 'p_rate_r');
    ['p_kv', 'p_longTh', 'p_srfTh', 'p_longWait', 'p_prefixHit', 'p_reqnum',
     'p_p_dp', 'p_p_tp', 'p_p_pp', 'p_p_ep', 'p_d_dp', 'p_d_tp', 'p_d_pp', 'p_d_ep'].forEach(id => {
      const el = $(id);
      if (el) el.addEventListener('input', () => {
        if (S.pdMode !== 'disagg' && id.indexOf('p_p_') === 0) copyParPtoD();
        scheduleSim();
      });
    });
    document.querySelectorAll('input[name="pdMode"]').forEach(r => {
      r.addEventListener('change', () => { if (r.checked) setPdMode(r.value); });
    });
    // Request Rate：编辑即切到速率驱动（用户意图 = 按 rate 注入）
    $('p_rate').addEventListener('input', () => {
      if ($('p_mode').value !== 'rate') { $('p_mode').value = 'rate'; syncRowVisibility(); }
      scheduleSim();
    });
    $('p_rate_r').addEventListener('input', () => {
      if ($('p_mode').value !== 'rate') { $('p_mode').value = 'rate'; syncRowVisibility(); }
      scheduleSim();
    });
    // Max Concurrency：编辑即切回闭环（并发槽位只在闭环模式生效）
    $('p_clientC').addEventListener('input', () => {
      if ($('p_mode').value !== 'closed') { $('p_mode').value = 'closed'; syncRowVisibility(); }
      scheduleSim();
    });
    ['p_chunked', 'p_policy', 'p_mode', 'p_prefix'].forEach(id =>
      $(id).addEventListener('change', () => { syncRowVisibility(); scheduleSim(); }));
    // 模块复位（summary 内的按钮需 preventDefault，避免触发 details 折叠）
    const bindReset = (id, fn, recal) => $(id).addEventListener('click', e => {
      e.preventDefault(); e.stopPropagation();
      fn();
      recal ? scheduleRecal(0) : scheduleSim(0);
    });
    bindReset('btnResetTest', resetTestParams, true);   // 含 ISL/OSL → 需重标定
    bindReset('btnResetSvc', resetServiceParams, false);
    bindReset('btnResetAdv', resetAdvancedParams, false);
    bindReset('btnResetWl', resetWorkload, true);
    $('btnResetAll').addEventListener('click', resetAll);
    // 工作负载假设（ISL/OSL 在测试参数配置区，同样触发重标定）
    ['p_isl', 'p_osl', 'w_cv', 'w_fixed', 'w_tpot'].forEach(id => $(id).addEventListener('input', scheduleRecal));
    $('btnAutoTpot').addEventListener('click', () => { $('w_tpot').value = ''; scheduleRecal(0); });
    $('btnRecal').addEventListener('click', () => scheduleRecal(0));
    $('btnSuggest').addEventListener('click', () => { if (!S.cal) return; applySuggest(); $('p_clientC').value = S.cal.C0; scheduleSim(0); });
    // 显示选项
    $('showBase').addEventListener('change', renderAll);
    $('showObs').addEventListener('change', renderAll);
  }

  function applyInitialTuning() {
    const tuning = initial.tuning;
    if (!tuning || !S.ds) return;
    clearTimeout(recalTimer);
    clearTimeout(simTimer);
    recalTimer = simTimer = null;
    S.cal = Object.assign(VPE.calibrate(S.ds, tuning.calibration.options), tuning.calibration.speed);
    const baselineRun = VPE.simulate(S.cal, tuning.baseline);
    S.baseline = {
      params: tuning.baseline, metrics: baselineRun.metrics,
      concRun: baselineRun.steps.map(step => [step.t, step.inflight || 0]),
      label: paramsLabel(tuning.baseline),
    };
    const p = tuning.params;
    setPair("p_mnbt", "p_mnbt_r", p.mnbt);
    setPair("p_mns", "p_mns_r", p.mns);
    setPair("p_mml", "p_mml_r", p.mml);
    const fields = {
      p_kv: p.kvTokens, p_bs: p.blockSize, p_longTh: p.longTh, p_policy: p.policy,
      p_srfTh: p.srfTh, p_longWait: p.longMaxWaitMs, p_prefixHit: p.prefixHit,
      p_mode: p.mode, p_rate: p.rate, p_rate_r: p.rate, p_clientC: p.clientC, p_reqnum: p.reqNum,
      p_isl: S.cal.isl, p_osl: S.cal.oslFixed || "",
      w_tpot: tuning.calibration.options.tpot == null ? "" : tuning.calibration.options.tpot * 1000,
    };
    for (const [id, value] of Object.entries(fields)) $(id).value = value;
    $("p_chunked").checked = p.chunked;
    $("p_prefix").checked = p.prefixCache;
    setParFields("p", p.pParallel);
    setParFields("d", p.dParallel);
    $("showBase").checked = true;
    const target = tuning.objective === "ttft" ? "TTFT" : "TPOT";
    $("inputStatus").textContent += " · 已应用 MCP " + target + " 调优";
    applyCalToUI();
    runSim();
    ganttFit();
    renderGantt();
  }

  function init() {
    bindPanel();
    bindBase();
    bindImport();
    bindImportClear();
    bindGantt();
    setPdMode(initial.pdMode, { silent: true });
    setSchedWaiting(true);
    loadInitialData();
    applyInitialTuning();
    renderStatsPanel();
    let resizeTimer;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderAll, 150);
    });
  }

  // 工作台 / MCP 远程写入参数：回填表单并同步重仿真（不经滑块步长舍入）
  window.paeApplyParams = over => {
    over = over || {};
    if (!S.ds) throw new Error("当前数据组未挂载请求分布图");
    if (over.mnbt != null) setPair('p_mnbt', 'p_mnbt_r', over.mnbt);
    if (over.mns != null) setPair('p_mns', 'p_mns_r', over.mns);
    if (over.mml != null) setPair('p_mml', 'p_mml_r', over.mml);
    if (over.kvTokens != null) $('p_kv').value = over.kvTokens;
    if (over.blockSize != null) $('p_bs').value = over.blockSize;
    if (over.chunked != null) $('p_chunked').checked = !!over.chunked;
    if (over.longTh != null) $('p_longTh').value = over.longTh;
    if (over.policy) $('p_policy').value = over.policy;
    if (over.srfTh != null) $('p_srfTh').value = over.srfTh;
    if (over.longMaxWaitMs != null) $('p_longWait').value = over.longMaxWaitMs;
    if (over.prefixCache != null) $('p_prefix').checked = !!over.prefixCache;
    if (over.prefixHit != null) $('p_prefixHit').value = over.prefixHit;
    if (over.mode) $('p_mode').value = over.mode;
    if (over.rate != null) { $('p_rate').value = over.rate; if ($('p_rate_r')) $('p_rate_r').value = over.rate; }
    if (over.clientC != null) $('p_clientC').value = over.clientC;
    if (over.reqNum != null) $('p_reqnum').value = over.reqNum;
    if (over.pdMode) setPdMode(over.pdMode, { silent: true });
    if (over.pParallel) setParFields('p', over.pParallel);
    if (over.dParallel) setParFields('d', over.dParallel);
    if (over.isl != null) $('p_isl').value = over.isl;
    if (over.osl != null) $('p_osl').value = over.osl;
    clearTimeout(simTimer); clearTimeout(recalTimer); simTimer = null; recalTimer = null;
    if (over.isl != null || over.osl != null) recalibrate();
    runSim();
    return window.paePageContext();
  };

  window.paePageContext = () => ({
    ready: Boolean(S.sim) && !simTimer && !recalTimer, dataset: S.ds?.name,
    params: { ...readParams(), isl: num("p_isl", 3500), osl: num("p_osl", 0) },
    result: S.sim?.metrics,
  });
  init();
})();
