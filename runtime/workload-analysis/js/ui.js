/* ui.js — 可视化渲染层（纯浏览器；window.PA.ui）
 *
 * 职责：三区布局内容渲染 —— 顶部摘要、左树（结构层/chunk/卡）、
 * 右侧算子条带 canvas（含利用率色带）+ 详情抽屉 + 三作用域统计表；
 * 以及通用对话框 / 进度模态 / 吐司。所有文案中文。
 *
 * 视图模型 vm（由 main.js 构建）：
 *   { id, rec, meta, segs: Map<rankKey, seg> }，seg 为完整解析结果
 *   （含 rows/map/minStart/windows/passes/markers，seg.js parse 输出）。
 * 选中描述 sel：{ rk: 数据来源 rankKey, kind:'file'|'pre'|'post'|'pass'|'layer'|'span',
 *                 passIdx, w0, w1, st?, t0?, t1?, spec?, specStep? }
 *   span = MTP 前/后处理间隙（无独立窗，用 t0/t1 直接定条带范围）。
 * run 下 pass/layer 经「第 k 个模型 chunk」换算到该卡 seg.passes 下标。
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.ui = api;
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var g = typeof globalThis !== 'undefined' ? globalThis
        : typeof window !== 'undefined' ? window
        : typeof self !== 'undefined' ? self : this;
  var U = g.PA.util, SEM = g.PA.models.SEMANTICS, D = g.PA.dataset;
  var MODELS = g.PA.models.MODELS;
  if (!U || !SEM || !D) throw new Error('ui.js: 请先加载 util/models/seg/stats/dataset.js');
  var $ = function (id) { return document.getElementById(id); };
  var app = null;             // main.js 注入的应用回调
  var vm = null;              // 当前数据集视图模型
  var sel = null;             // 当前选中描述
  var scopeChoice = 'A';      // 统计表作用域按钮
  var phaseNavCollapsed = false; // 上方 Prefill/Decode 方块是否收起
  var kernRects = [];         // 条带命中缓存 [rect]
  var rowH = 13, utilH = 7;
  var TREE_CAP = 300;     // 左树一层 chunk 最多展开这么多层，其余只留一条提示
  var BAND_CAP = 4000;    // 条带超过这么多个算子时按像素合并，避免整段重复前向把页面画死

  /* ---------------- 通用 DOM ---------------- */
  function h(tag, cls, txt) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (txt != null) el.textContent = txt;
    return el;
  }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }

  /* ---------------- 吐司 ---------------- */
  function toast(text, kind) {
    var t = h('div', 'toast ' + (kind || ''), text);
    $('toasts').appendChild(t);
    setTimeout(function () { t.style.opacity = '0'; t.style.transition = 'opacity .3s'; }, 3600);
    setTimeout(function () { if (t.parentNode) t.parentNode.removeChild(t); }, 4000);
  }

  /* ---------------- 对话框 / 进度模态 ---------------- */
  function dialog() { return { mask: $('mask'), title: $('dgTitle'), body: $('dgBody'), foot: $('dgFoot') }; }
  function showDlg(title, bodyEl, footEl) {
    var d = dialog();
    clear(d.title); clear(d.body); clear(d.foot);
    d.title.appendChild(document.createTextNode(title));
    if (bodyEl) d.body.appendChild(bodyEl);
    if (footEl) d.foot.appendChild(footEl);
    d.mask.classList.add('show');
    return d;
  }
  function hideDlg() { dialog().mask.classList.remove('show'); }
  function btnRow(btns) {
    var f = h('div', '');
    btns.forEach(function (b) {
      var el = h('button', b.cls || '', b.label);
      el.onclick = function () { if (b.fn) b.fn(el); };
      if (b.danger) el.classList.add('danger');
      if (b.primary) el.classList.add('primary');
      f.appendChild(el);
    });
    return f;
  }
  /** 确认框 → Promise<bool> */
  function confirmBox(title, bodyHtml, opts) {
    opts = opts || {};
    return new Promise(function (res) {
      var body = h('div', '');
      body.innerHTML = bodyHtml || '';
      var foot = btnRow([
        { label: opts.okLabel || '确定', primary: true, fn: function () { hideDlg(); res(true); } },
        { label: '取消', fn: function () { hideDlg(); res(false); } }
      ]);
      showDlg(title, body, foot);
    });
  }
  /** 进度模态：update(pct,msg) / fail(msg) / done(msg[, autoCloseMs])；opts.log=true 时
   * 返回 log(cls, text)：cls ∈ 'ok'|'err'|'warn'|'dim'，追加到模态内滚动日志（导入回显用）。
   * opts.title：对话框标题（默认「解析进度」）。done 第二参给定时：完成态停留
   * autoCloseMs 毫秒后自动关闭（打开记录的后台算子明细解析用——完成即展示界面，
   * 无需点「完成」）；期间对话框被新的 showDlg 替换则不再触碰新框（防误关）。 */
  function progressBox(title, opts) {
    opts = opts || {};
    var body = h('div', '');
    body.appendChild(h('div', '', title));
    var bar = h('div'); bar.id = 'prog';
    var fill = h('i');
    bar.appendChild(fill);
    var msgEl = h('div', '', '准备中…');
    msgEl.style.marginTop = '6px'; msgEl.style.color = 'var(--fg2)'; msgEl.style.fontSize = '12px';
    body.appendChild(bar); body.appendChild(msgEl);
    var warnEl = h('div', 'warnbox');
    warnEl.style.display = 'none';
    body.appendChild(warnEl);
    var logBox = null;
    if (opts.log) { logBox = h('div', ''); logBox.id = 'prog-log'; body.appendChild(logBox); }
    showDlg(opts.title || '解析进度', body, null);
    var done = false;
    var alive = function () { return dialog().body.contains(body); }; // 本模态仍挂在当前对话框（未被替换）
    return {
      update: function (pct, msg) {
        if (done) return;
        fill.style.width = Math.round((pct || 0) * 100) + '%';
        msgEl.textContent = msg || '';
      },
      warn: function (msg) {
        warnEl.style.display = 'block';
        warnEl.appendChild(h('div', '', msg));
      },
      log: function (cls, text) {
        if (!logBox || done) return;
        var d = h('div', 'il' + (cls ? ' il-' + cls : ''), text);
        logBox.appendChild(d);
        logBox.scrollTop = logBox.scrollHeight;
      },
      fail: function (err) {
        if (!alive()) return; // 对话框已被替换——不动新框
        done = true;
        clear(dialog().foot);
        dialog().foot.appendChild(btnRow([{ label: '关闭', fn: hideDlg }]));
        var eb = h('div', 'errbox');
        eb.textContent = (err && err.message) ? err.message : String(err);
        body.insertBefore(eb, warnEl);
        fill.style.width = '100%';
        msgEl.textContent = '导入失败';
      },
      done: function (msg, autoCloseMs) {
        if (!alive()) return; // 对话框已被替换——不动新框
        done = true;
        fill.style.width = '100%';
        msgEl.textContent = msg || '完成';
        if (autoCloseMs) { // 完成即自动关闭（打开记录后台解析：直接展示界面）
          setTimeout(function () { if (alive()) hideDlg(); }, autoCloseMs);
          return;
        }
        clear(dialog().foot);
        dialog().foot.appendChild(btnRow([{ label: '完成', primary: true, fn: hideDlg }]));
      }
    };
  }

  /* ---------------- 算子类型/颜色 ---------------- */
  var COMM_KW = ['hccl', 'rccl', 'allreduce', 'allgather', 'reducescatter', 'hccs',
    'receive', 'notify', 'remote', 'sendrecv', 'comm_', 'memcpyasync'];
  var SWA_KW = [], C4A_KW = [], C128A_KW = [], MOE_KW = [];
  MODELS.forEach(function (m) {
    (m.typeHints.SWA || []).forEach(function (k) { if (SWA_KW.indexOf(k) < 0) SWA_KW.push(k); });
    (m.typeHints.C4A || []).forEach(function (k) { if (C4A_KW.indexOf(k) < 0) C4A_KW.push(k); });
    (m.typeHints.C128A || []).forEach(function (k) { if (C128A_KW.indexOf(k) < 0) C128A_KW.push(k); });
    (m.typeHints.MoE || []).forEach(function (k) { if (MOE_KW.indexOf(k) < 0) MOE_KW.push(k); });
  });
  function hasAny(name, kws) {
    for (var i = 0; i < kws.length; i++) {
      var k = kws[i];
      if (k.length >= 3 && name.indexOf(k) >= 0) return true;
    }
    return false;
  }
  var CAT = { SWA: 'c-swa', C4A: 'c-c4a', C128A: 'c-c128', Dense: 'c-dense', DSA: 'c-dsa',
              SFA: 'c-sfa', LA: 'c-la', FA: 'c-fa', SA: 'c-sa', MoE: 'c-moe', comm: 'c-comm', cast: 'c-cast',
              argmax: 'c-arg', marker: 'c-mark', other: 'c-other' };
  /* 当前数据集模型（mount 时重链后设置）：catOf 的模型专属类别（GLM5.1 的
   * Dense 稠密层 / DSA 注意、Qwen3.5 系列的 LA 线性注意 / FA 全注意、MiniMax-M3 的
   * SA 稀疏注意）只对声明了该 typeHints 的模型生效——避免跨模型关键字误染（如
   * DeepSeek MoE 的 DequantSwiGLU 含 SwiGLU 子串、DeepSeek SWA 提示含 SparseAttention
   * 子串会误染 MiniMax 的 SparseAttentionScore）。 */
  var CUR_MODEL = null;
  function catOf(name) {
    if (!name) return 'other';
    if (name.indexOf('HcPre') === 0 || name.indexOf('HcPost') === 0) return 'marker';
    if (name.indexOf('Cast') >= 0 && name.indexOf('ArgMax') < 0) return 'cast';
    if (name.indexOf('ArgMax') >= 0) return 'argmax';
    if (hasAny(name, COMM_KW)) return 'comm';
    if (hasAny(name, MOE_KW)) return 'MoE';       // MegaMoe… 含 Moe；先于注意层判定
    if (CUR_MODEL) { // 模型专属类别；须先于 SWA（SparseFlashAttention 含 Attn 子串）
      if (CUR_MODEL.typeHints.Dense && hasAny(name, CUR_MODEL.typeHints.Dense)) return 'Dense';
      if (CUR_MODEL.typeHints.DSA && hasAny(name, CUR_MODEL.typeHints.DSA)) return 'DSA';
      if (CUR_MODEL.typeHints.SFA && hasAny(name, CUR_MODEL.typeHints.SFA)) return 'SFA';
      if (CUR_MODEL.typeHints.LA && hasAny(name, CUR_MODEL.typeHints.LA)) return 'LA';
      if (CUR_MODEL.typeHints.FA && hasAny(name, CUR_MODEL.typeHints.FA)) return 'FA';
      if (CUR_MODEL.typeHints.SA && hasAny(name, CUR_MODEL.typeHints.SA)) return 'SA';
      // Dense 模型（Qwen3.5-27B）：FFN 算子归 MoE 色桶（模型专属，避免污染跨模型联合关键字）
      if (CUR_MODEL.denseFFN && CUR_MODEL.typeHints.FFN && hasAny(name, CUR_MODEL.typeHints.FFN)) return 'MoE';
    }
    if (hasAny(name, SWA_KW)) return 'SWA';
    if (hasAny(name, C4A_KW)) return 'C4A';
    if (hasAny(name, C128A_KW)) return 'C128A';
    return 'other';
  }
  function catColor(cat) {
    var v = CAT[cat] || 'c-other';
    var css = getComputedStyle(document.documentElement).getPropertyValue('--' + v).trim();
    return css || '#6e8296';
  }
  /** 主题 CSS 变量取色（亮/暗双主题画布渲染用）；变量缺失回退暗色默认值 */
  function themeColor(v, fb) {
    var css = getComputedStyle(document.documentElement).getPropertyValue('--' + v).trim();
    return css || fb;
  }
  /** 模型展开表第 j 层类型（1 起），未命中返回 null */
  function modelLayerType(model, j) {
    if (model && model._expanded && model._expanded[j]) return model._expanded[j].type;
    return null;
  }
  /** 注意层类型 → 颜色（仅模型库已知类型；未知返回 null） */
  function tyColorOf(ty) {
    return ty === 'SWA' ? catColor('SWA') : ty === 'C4A' ? catColor('C4A')
      : ty === 'C128A' ? catColor('C128A') : ty === 'Dense' ? catColor('Dense')
      : ty === 'DSA' ? catColor('DSA') : ty === 'SFA' ? catColor('SFA') : ty === 'LA' ? catColor('LA')
      : ty === 'FA' ? catColor('FA') : ty === 'SA' ? catColor('SA') : null;
  }
  /** Dense 模型（声明 denseFFN，如 Qwen3.5-27B）：后半层为 FFN 而非 MoE */
  function isDenseModel() {
    return !!(CUR_MODEL && CUR_MODEL.denseFFN);
  }
  /** 后半层模块名：Dense 模型 = FFN 阶段；MoE 模型 = MoE 阶段 */
  function moeLabel() { return isDenseModel() ? 'FFN 阶段' : 'MoE 阶段'; }
  /** 层型 → 注意半层阶段专属名（区别于通用「注意力阶段」，以示 LA/FA 等结构差异）：
   *  LA=GDN 线性注意（LinearAttention）、FA=GQA 全注意（FullAttention）、
   *  SWA=滑窗注意（SlidingWindowAttention）、SA=稀疏注意（SparseAttention）；
   *  代号型层型（C4A/C128A/DSA/Dense）原样显示；层型未知（未命中模型）回退通用名 */
  var ATTN_PHASE_NAME = { LA: 'LinearAttention', FA: 'FullAttention', SWA: 'SlidingWindowAttention',
                          SA: 'SparseAttention', SFA: 'SparseFlashAttention' };
  function isFfnHalf(w) { return !!(w && w.kind === 'moe' && w.ffn && !w.moe); }
  function nameOfPhase(model, j, w) {
    if (w.kind === 'moe') return isFfnHalf(w) ? 'FFN 阶段' : moeLabel();
    if (w.kind !== 'attn') return null;
    var ty = modelLayerType(model, j);
    return ty ? (ATTN_PHASE_NAME[ty] || ty) : '注意力阶段';
  }
  /** 半层窗阶段短名（树 tag / 采样窗副标题用） */
  function winKindName(w) {
    return w.kind === 'attn' ? '注意' : w.kind === 'moe' ? (isFfnHalf(w) || isDenseModel() ? 'FFN' : 'MoE') : null;
  }
  /** 左树层 tag：Qwen 对窗 LA/FA → GDN+FFN|MoE / GQA+FFN|MoE；模型未知时用窗 la/fa。
   *  MiniMax FA 整层单窗等仍显示模型层型（FA/SA）。 */
  function layerTagTxt(col, u, isPair) {
    var w0 = u && u.w0, w1 = u && u.w1;
    var moeHalf = !!(w1 && (w1.moe || (w1.kind === 'moe' && !isFfnHalf(w1))) && !isDenseModel());
    var half = moeHalf ? 'MoE' : 'FFN';
    var ty = col && col.ty;
    var isLa = ty === 'LA' || !!(w0 && w0.la && !w0.fa);
    var isFa = ty === 'FA' || !!(w0 && w0.fa && !w0.la);
    if (isPair && isLa) return 'GDN+' + half;
    if (isPair && isFa) return 'GQA+' + half;
    var w0t = winKindName(w0), w1t = w1 ? winKindName(w1) : null;
    return ty || (isPair ? ((w0t || '?') + '+' + (w1t || '?')) : (w0t || '?')) || null;
  }
  /** 半层窗颜色：MoE 半层 → MoE 色；注意半层 → 层型色；
   *  kind 未知但模型库层型已知时按「层 = 注意力半层 + MoE 半层」架构假设
   *  （同单位第 2 窗（order=1）视为 MoE 半层），否则灰（other）。 */
  function halfColorOf(model, j, w, order) {
    if (w && w.kind === 'moe') return catColor('MoE');
    if (w && w.kind === 'attn') return tyColorOf(modelLayerType(model, j)) || catColor('other');
    if (!w || !model) return catColor('other');
    var tyC = tyColorOf(modelLayerType(model, j));
    return tyC ? (order === 1 ? catColor('MoE') : tyC) : catColor('other');
  }
  /** 层单位 → 双色 {c1, c2, ty}：左半 = w0 半层色，右半 = w1 半层色 */
  function unitColors(model, g, u) {
    var ty = modelLayerType(model, g);
    var w0 = u.w0, w1 = u.w1;
    var c1 = halfColorOf(model, g, w0, 0);
    var c2 = w1 ? halfColorOf(model, g, w1, 1) : null;
    return { c1: c1, c2: c2, ty: ty };
  }
  /** 层的阶段子行（注意半层 = 层型专属名如「LinearAttention」，后半层 = FFN/MoE 阶段，
   *  两行各自窗口/耗时/颜色/可选中）。base: { rk, passIdx, layerJ, st?, chunkK? } ——
   *  行 sel 复用该基础字段。kind 未识别时退化为「子窗 1/2」行；单窗层（非 pair）
   *  返回空（无细分阶段）。 */
  function phaseRowsOf(model, u, base) {
    var out = [];
    if (!u.w1) return out;
    var g = base.layerJ;
    var named = [u.w0, u.w1].map(function (w) {
      return { w: w, nm: nameOfPhase(model, g, w) };
    });
    var list;
    if (named[0].nm && named[1].nm) {
      list = u.w0.kind === 'attn' ? named : [named[1], named[0]]; // 注意半层先行展示
    } else if (named[0].nm || named[1].nm) {
      var known = named[0].nm ? 0 : 1, other = 1 - known;
      list = [named[known], { w: named[other].w, nm: null }];
    } else {
      list = named;
    }
    list.forEach(function (it, i) {
      var w = it.w;
      var sel = {
        rk: base.rk, kind: 'layer', passIdx: base.passIdx,
        w0: w.k, w1: null, phase: true, layerJ: g
      };
      if (base.st != null) { sel.st = base.st; sel.chunkK = base.chunkK; }
      out.push({
        label: it.nm || (i === 0 ? '子窗 1（未识别）' : '子窗 2（未识别）'),
        sub: U.fmtUs(w.e - w.s),
        bw: halfColorOf(model, g, w, i),
        sel: sel
      });
    });
    return out;
  }

  /* ---------------- 层/chunk 换算（与 dataset.js 同口径） ---------------- */
  function modelPassIndexes(seg) { // seg.passes 中非采样 chunk 的下标序列
    var out = [];
    for (var i = 0; i < seg.passes.length; i++) if (!seg.passes[i].sampling) out.push(i);
    return out;
  }
  function passWindowsOf(seg, pass) { // 模型窗（短窗/模型尾窗/MTP 投机窗剔除，与 dataset.modelWindowsOfPass 同口径）
    var out = [];
    for (var i = pass.winLo; i <= pass.winHi; i++) {
      var w = seg.windows[i];
      if (!w.short && !w.tail && !w.spec) out.push(w);
    }
    return out;
  }
  function passIsMtp(p, seg) {
    if (p && p.mtp) return true;
    if (!p || !seg || p.winLo == null) return false;
    var n = 0, nSpec = 0;
    for (var i = p.winLo; i <= p.winHi; i++) {
      if (!seg.windows[i]) continue;
      n++;
      if (seg.windows[i].spec) nSpec++;
    }
    return n > 0 && nSpec === n;
  }
  /** MTP 投机步树节点：前处理 / FA 全注意 / MoE / 后处理。
   * 一个 chunk 可含多步（hc：主 ArgMax 后整段投机突发常为独立一个 chunk；Qwen：一步一个 chunk）——
   * 按窗 specStep 分组，一步一节点；hc 注意窗是无 role 的 kind 窗（SWA），标签
   * 随 scheme 切换 */
  function mtpPassNodes(seg, p, pi, rk) {
    var isHc = seg.scheme === 'hc';
    var steps = [], byStep = {};
    for (var w = p.winLo; w <= p.winHi; w++) {
      var ww = seg.windows[w];
      if (!ww || !ww.spec || !ww.specStep) continue;
      var st = byStep[ww.specStep];
      if (!st) { st = byStep[ww.specStep] = { step: ww.specStep, wins: [] }; steps.push(st); }
      st.wins.push(ww);
    }
    var out = [];
    steps.forEach(function (st) {
      var faW = null, moeW = null, postW = null, pre = null, postSpan = null;
      st.wins.forEach(function (ww) {
        if (ww.specPreS != null && ww.specPreE != null && ww.specPreE > ww.specPreS) {
          pre = { s: ww.specPreS, e: ww.specPreE };
        }
        if (ww.specPost) postW = ww;
        else if (ww.specPostS != null && ww.specPostE != null && ww.specPostE > ww.specPostS) {
          postSpan = { s: ww.specPostS, e: ww.specPostE };
        }
        if ((ww.role === 'attn' || ww.role === 'single') && (ww.fa || ww.la) && !ww.specPost) faW = ww;
        else if (ww.role === 'moe') moeW = ww;
        else if (!ww.role && ww.kind === 'attn' && !ww.specPost) faW = ww; // hc SWA 注意窗
        else if (!ww.role && ww.kind === 'moe') moeW = ww;                // hc MoE 窗
      });
      var kids = [];
      if (pre) kids.push({
        label: '前处理', sub: U.fmtUs(pre.e - pre.s),
        sel: { rk: rk, kind: 'span', t0: pre.s, t1: pre.e, passIdx: pi, spec: 'pre', specStep: st.step },
        bw: catColor('cast')
      });
      if (faW) kids.push({
        label: isHc ? 'SWA 注意' : (faW.la && !faW.fa ? 'GDN 线性注意' : 'FA 全注意'), sub: U.fmtUs(faW.e - faW.s),
        sel: { rk: rk, kind: 'layer', passIdx: pi, w0: faW.k, w1: null, spec: 'fa', specStep: st.step },
        bw: catColor('FA')
      });
      if (moeW) kids.push({
        label: 'MoE', sub: U.fmtUs(moeW.e - moeW.s),
        sel: { rk: rk, kind: 'layer', passIdx: pi, w0: moeW.k, w1: null, spec: 'moe', specStep: st.step },
        bw: catColor('MoE')
      });
      if (postW) kids.push({
        label: '后处理', sub: U.fmtUs(postW.e - postW.s),
        sel: { rk: rk, kind: 'layer', passIdx: pi, w0: postW.k, w1: null, spec: 'post', specStep: st.step },
        bw: catColor('argmax')
      });
      else if (postSpan) kids.push({
        label: '后处理', sub: U.fmtUs(postSpan.e - postSpan.s),
        sel: { rk: rk, kind: 'span', t0: postSpan.s, t1: postSpan.e, passIdx: pi, spec: 'post', specStep: st.step },
        bw: catColor('argmax')
      });
      out.push({
        label: '投机步 ' + st.step,
        sub: (isHc ? 'SWA+MoE' : mtpModTxt(seg)) + ' · ' + U.fmtUs(st.wins[st.wins.length - 1].e - st.wins[0].s),
        tag: 'MTP',
        closed: true,
        children: kids,
        sel: { rk: rk, kind: 'pass', passIdx: pi, spec: 'mtp', specStep: st.step },
        bw: catColor('argmax')
      });
    });
    return out;
  }
  function mtpGroupNode(nodes, modTxt) {
    if (!nodes.length) return null;
    // 步数 = 不同 specStep 数：hc 步号按主 chunk 重置（N 次 decode × 3 步 → MTP×3，
    // 即投机深度）；Qwen 步号全局递增 → 与节点数一致
    var seen = {}, nStep = 0;
    nodes.forEach(function (nd) {
      var s = nd.sel && nd.sel.specStep;
      if (s != null && !seen[s]) { seen[s] = true; nStep++; }
    });
    return {
      label: '投机推理（MTP×' + (nStep || nodes.length) + ' · ' + (modTxt || 'FA+MoE') + '）',
      rowCls: 't1',
      children: nodes
    };
  }
  /** 把 MTP 步挂到所属 Prefill/Decode chunk 下（不再与 Prefill 平级成组） */
  function attachMtpKids(pNode, seg, p, pi, rk) {
    var kids = mtpPassNodes(seg, p, pi, rk);
    if (!kids.length) return 0;
    var wrap = mtpGroupNode(kids, mtpModTxt(seg));
    wrap.closed = true;
    wrap.rowCls = null;
    pNode.children.push(wrap);
    return kids.length;
  }
  function mtpStepCount(seg, p) {
    var seen = {}, n = 0;
    if (!p || p.winLo == null) return 0;
    for (var i = p.winLo; i <= p.winHi; i++) {
      var w = seg.windows[i];
      var s = w && w.specStep;
      if (s != null && !seen[s]) { seen[s] = true; n++; }
    }
    return n;
  }
  /* ---------------- chunk 相位（Prefill/Decode）标签 ----------------
   * 主模型 chunk 必有 phase（seg.ensurePhase）；UI 相位内 1 起编号（Prefill 1 /
   * Decode 2…）。chunked prefill 长序列被切成多个 Prefill chunk 时序号自然区分。 */
  function phaseTagOf(phase, n) {
    return phase === 'decode' ? 'Decode ' + n : 'Prefill ' + n;
  }
  /** 相位内编号序列：[{phase}] → 每项该相位第几个（1 起；无相位/未标注 = 0） */
  function phaseSeqOf(list) {
    var c = { prefill: 0, decode: 0 }, out = [];
    for (var i = 0; i < list.length; i++) {
      var p = list[i];
      if (!p || p.sampling || p.mtp) { out.push(0); continue; }
      var ph = p.phase === 'decode' ? 'decode' : 'prefill';
      if (ph === 'decode') { c.decode++; out.push(c.decode); }
      else { c.prefill++; out.push(c.prefill); }
    }
    return out;
  }
  /** chunk → 层单位 [{w0,w1|null}]；直接复用 dataset.unitsOfWindows（pair 交替校验同口径） */
  function unitsOf(ws) {
    var u = D.unitsOfWindows(ws);
    return u.units.map(function (x) {
      return x.kind === 'pair' ? { w0: x.w0, w1: x.w1 } : { w0: x.w0, w1: null };
    });
  }
  function unitDur(u) {
    return u.w1 ? (u.w1.e - u.w0.s) : (u.w0.e - u.w0.s);
  }
  /** 层单位 → 统计/条带作用域：窗口对（时间域） */
  function pairSpan(u) { return { s: u.w0.s, e: u.w1 ? u.w1.e : u.w0.e }; }

  /* ---------------- 单卡 PP 分片覆盖描述 ----------------
   * whole 单卡开 PP：记录 ppPrefix = { stage, layers, total, tail }。
   * tail = 卡内含采样头算子（ArgMax，lm_head 只在末 stage）→ 分片覆盖模型尾部，
   * 否则按首 stage 前缀标注；层号统一用全局层号（tail 时本地单位 j → total-L+j）。 */
  function ppCovTxt(rec) { // '前 20/78 层' / '后 10/43 层'
    var pp = rec.ppPrefix;
    if (!pp) return '';
    return (pp.tail ? '后 ' : '前 ') + pp.layers + '/' + (pp.total || rec.layers) + ' 层';
  }
  function ppLayerOff(rec, nLocal) { // 本地单位数 → 全局层号偏移（非 tail 分片 = 0）
    var pp = rec.ppPrefix;
    return (pp && pp.tail) ? (pp.total - nLocal) : 0;
  }

  /* 选中描述对应 (seg, pass, unit, t0, t1)。sel.kind:
   *   file: 全文件；pre/post: 前/后处理时间带；
   *   pass: 该 chunk [p.s, p.e]；layer: 该层窗口对；span: 显式 [t0, t1]（MTP 前/后处理间隙）。 */
  function resolveSel(vm, sel, seg) {
    var out = { seg: seg, t0: null, t1: null, passIdx: -1, unit: null };
    if (!seg) return out;
    var rk = sel.rk;
    if (sel.kind === 'file') { out.t0 = -Infinity; out.t1 = Infinity; return out; }
    if (sel.kind === 'span' && sel.t0 != null && sel.t1 != null) {
      out.t0 = sel.t0; out.t1 = sel.t1;
      out.passIdx = sel.passIdx != null ? sel.passIdx : -1;
      return out;
    }
    var primaryIdx = 0;
    if (vm.rec.form === 'whole') {
      primaryIdx = vm.rec.primaryIdx || 0;
      var prim = seg.passes[primaryIdx];
      var ws = passWindowsOf(seg, prim);
      if (sel.kind === 'pre') {
        var first = prim && seg.windows[prim.winLo];
        out.t0 = 0; out.t1 = first ? first.s : 0;
        if (seg.scheme === 'qwen' && first) {
          var qIdxs = (seg.markers && seg.markers.hcPreStart) || [];
          var qIx = null;
          for (var qi = 0; qi < qIdxs.length; qi++) {
            if (qIdxs[qi].s <= first.s) qIx = qIdxs[qi];
            else break;
          }
          var casts = (seg.markers && seg.markers.cast) || [];
          var cs = null;
          for (var ci = 0; ci < casts.length; ci++) {
            if (casts[ci].s <= first.s) cs = casts[ci];
            else break;
          }
          var qPre = qIx || cs;
          out.t0 = qPre ? qPre.s : 0;
          out.t1 = first.s;
        } else if (seg.scheme === 'step' && first) {
          var sms = (seg.markers && seg.markers.slotMap) || [];
          var sm = null;
          for (var smi = 0; smi < sms.length; smi++) {
            if (sms[smi].s <= first.s) sm = sms[smi];
            else break;
          }
          if (sm) { out.t0 = sm.s; out.t1 = first.s; }
        } else if ((seg.scheme === 'hc' || seg.scheme === 'glm') && first) {
          // hc / GLM5.2 前处理带：首窗前最后一个 Index 锚点 ~ 首窗起点；
          // 无 Index 证据（旧工具链/GLM5.1）→ 保持 [0, first.s) 整段
          var idxs = (seg.markers && seg.markers.hcPreStart) || [];
          var ix = null;
          for (var xi = 0; xi < idxs.length; xi++) {
            if (idxs[xi].s <= first.s) ix = idxs[xi];
            else break;
          }
          if (ix) { out.t0 = ix.s; out.t1 = first.s; }
        }
      } else if (sel.kind === 'post') {
        var lastW = ws.length ? ws[ws.length - 1] : null;
        out.t0 = lastW ? lastW.e : 0;
        out.t1 = vm.rec.summary ? vm.rec.summary.modelEndUs : (lastW ? lastW.e : 0);
        if (seg.scheme === 'qwen' && prim) {
          for (var ti = prim.winHi; ti >= prim.winLo; ti--) {
            var tw = seg.windows[ti];
            if (tw && tw.tail && !tw.spec) { out.t0 = tw.s; break; }
          }
        }
      }
    }
    if (sel.kind === 'pass' || sel.kind === 'layer') {
      var pi = sel.passIdx;
      if (pi == null) pi = primaryIdx;
      if (pi < 0 || pi >= seg.passes.length) return out;
      var p = seg.passes[pi];
      out.passIdx = pi;
      if (sel.kind === 'pass') { out.t0 = p.s; out.t1 = p.e; }
      else if (sel.kind === 'layer' && sel.w0 != null) {
        out.unit = { w0: seg.windows[sel.w0], w1: sel.w1 != null ? seg.windows[sel.w1] : null };
        var sp = pairSpan(out.unit);
        out.t0 = sp.s; out.t1 = sp.e;
      }
    }
    if (sel.kind === 'file' || out.t0 === null) { out.t0 = -Infinity; out.t1 = Infinity; }
    return out;
  }

  /* ---------------- 摘要条 ---------------- */
  function renderSummary() {
    var bar = $('summbar'); clear(bar);
    var rec = vm.rec;
    // 形态：多 stage = 真 PP 切分；单 stage 多卡 = tp/ep 并行副本（无 PP 切分，不冠 PP）
    var formTxt = '单卡整模型';
    if (rec.form === 'run') {
      if ((rec.stages || []).length > 1) formTxt = 'PP 分卡 · ' + (rec.ranks || []).length + ' 卡';
      else if ((rec.ranks || []).length > 1) formTxt = rec.ranks.length + ' 卡并行（无 PP 切分）';
      else formTxt = '单卡';
    }
    kv(bar, '形态', formTxt);
    kv(bar, '识别', rec.confidence === 'exact'
      ? (rec.ppPrefix ? '已匹配（分片推断）' : '已匹配')
      : rec.confidence === 'unknown' ? '未匹配'
      : rec.confidence === 'weak' ? '弱匹配'
      : (rec.confidence || ''));
    if (rec.model) kv(bar, '模型', rec.model.id);
    if (rec.layers) kv(bar, '层数', String(rec.layers));
    if (rec.ppPrefix) { // 单卡 whole 开 PP：仅含一个 stage 的层，整模型为推断
      kv(bar, 'PP 分片', '单卡' + ppCovTxt(rec) + ' · 推断 PP≥' + rec.ppPrefix.stage + ' 级'
        + (rec.ppPrefix.tail ? ' · 末 stage' : ''));
    }
    if (rec.form === 'whole' && rec.layerRefs) { // 混合单位形态（GLM5.1：Dense 单窗 + DSA 对窗）
      var nS = 0, nP = 0;
      rec.layerRefs.forEach(function (r) { r.kind === 'pair' ? nP++ : nS++; });
      if (nS && nP) kv(bar, '层形态', nS + ' 单窗 + ' + nP + ' 对窗');
    }
    if (rec.form === 'whole') {
      var s = rec.summary || {};
      if (s.modelStartUs != null) kv(bar, '主模型', U.fmtUs(s.modelEndUs - s.modelStartUs));
      if (s.preUs != null) kv(bar, '前处理', U.fmtUs(s.preUs));
      if (s.postUs != null) kv(bar, '后处理', U.fmtUs(s.postUs));
      if (s.moeForm) kv(bar, 'MoE 形态', moeFormLabel(s.moeForm));
      if (s.mtpN > 0) kv(bar, '投机推理', 'MTP×' + s.mtpN + '（' + mtpModTxt(null, rec) + '）');
      else if (s.specCount != null) kv(bar, '投机推理', s.specCount + ' 次');
      // 退化 whole（无层标记）记录 passes 为空集合（老缓存可能缺字段——判空防崩）
      var ps = rec.passes || [];
      kv(bar, '主 Chunk', String(ps.length ? (rec.primaryIdx + 1) : 0) + '/' + ps.length);
    } else {
      var s2 = rec.summary || {};
      kv(bar, 'Stage', String(s2.nStage || 0));
      kv(bar, 'chunk 切分', (s2.chunkN || 0) + ' 段');
      if (s2.moeForm) kv(bar, 'MoE 形态', moeFormLabel(s2.moeForm));
      if (rec.ranges && rec.ranges.length) {
        var rs = rec.ranges.filter(function (r) { return r[1] > 0; })
          .map(function (r) { return r[0] + '-' + r[1]; });
        if (rs.length) kv(bar, '层区间', rs.join(' / '));
      }
    }
    if (rec.warnings && rec.warnings.length) {
      var wb = h('button', 'danger', '警告 ×' + rec.warnings.length);
      wb.style.fontSize = '11px'; wb.style.padding = '1px 8px';
      wb.onclick = function () {
        var body = h('div', '');
        var wb2 = h('div', 'warnbox');
        rec.warnings.forEach(function (w) { wb2.appendChild(h('div', '', w)); });
        body.appendChild(wb2);
        var foot = btnRow([{ label: '关闭', fn: hideDlg }]);
        showDlg('解析警告（' + rec.warnings.length + '）', body, foot);
      };
      bar.appendChild(wb);
    }
    // 数据来源（多卡代表）
    if (rec.form === 'run') {
      var src = h('span', '', '');
      src.style.marginLeft = 'auto'; src.style.color = 'var(--fg3)'; src.style.fontSize = '11px';
      src.textContent = (rec.ranks || []).filter(function (r) { return !r.err; }).length
        + '/' + (rec.ranks || []).length + ' 卡解析成功 · 统计来源：选中卡';
      bar.appendChild(src);
    }
  }
  function kv(bar, k, v) {
    var el = h('span', 'kv');
    el.appendChild(h('span', 'k', k));
    el.appendChild(h('span', 'v', v));
    bar.appendChild(el);
  }
  /** hc MoE 实测形态 → 展示标签（Dispatch+Combine 两算子分立 = MC2 未启用） */
  function moeFormLabel(f) {
    if (f === 'MegaMoE') return 'MegaMoE 全融合';
    if (f === 'Dispatch+Combine') return 'Dispatch+Combine（MC2 未启用）';
    return f;
  }
  /** 记录是否 hc 链（模型库声明 chain:'hc' 或首卡 seg.scheme==='hc'）——MTP/投机文案用 */
  function recIsHc(rec) {
    if (rec && rec.model && rec.model.chain === 'hc') return true;
    if (rec && rec.ranks && rec.ranks.length && vm && vm.segs) {
      var s0 = vm.segs.get(rec.ranks[0].key);
      if (s0 && s0.scheme === 'hc') return true;
    }
    return false;
  }
  /** MTP 模块标签：hc = SWA+MoE；GLM5.2 = Indexer+SFA+MoE；其余（含 GLM5.1）= FA+MoE */
  function mtpModTxt(seg, rec) {
    rec = rec || (vm && vm.rec);
    if ((seg && seg.scheme === 'hc') || recIsHc(rec)) return 'SWA+MoE';
    if (rec && rec.model && rec.model.id === 'GLM5.2') return 'Indexer+SFA+MoE';
    if (seg && seg.scheme === 'mm3') return 'GQA+FFN';
    if (rec && rec.model && rec.model.denseFFN) return 'GDN+FFN';
    return 'FA+MoE';
  }

  /* ---------------- 左树 ---------------- */
  /* 树数据节点：{ label, sub, cls?, sel?, cat?, cat2?, children?, nodeCls } */
  function nodeRow(n) {
    var wrap = h('div', 't-node');
    var row = h('div', 't-row');
    if (n.children && n.children.length) {
      var ar = h('span', 'ar', n.closed ? '▸' : '▾');
      row.appendChild(ar);
      n._ar = ar;
      wrap._open = !n.closed;
    } else {
      row.appendChild(h('span', 'ar', ''));
    }
    if (n.bw) {
      var bw = h('i', 'bw');
      bw.style.background = n.bw2
        ? 'linear-gradient(90deg,' + n.bw + ' 50%,' + n.bw2 + ' 50%)'
        : n.bw;
      row.appendChild(bw);
    }
    row.appendChild(h('span', 'lb', n.label));
    if (n.tag) row.appendChild(h('span', 'tag', n.tag));
    if (n.title) row.title = n.title;
    if (n.sub) {
      var s = h('span', 'sub', n.sub);
      if (n.subWarn) { s.style.color = 'var(--warn)'; }
      row.appendChild(s);
    }
    if (n.sel) {
      row.onclick = function (ev) {
        if (ev && ev.stopPropagation) ev.stopPropagation();
        if (!sel || !sameSel(sel, n.sel)) { setSel(n.sel); }
      };
      if (sel && sameSel(sel, n.sel)) row.classList.add('sel');
    }
    if (n.rowCls) row.classList.add(n.rowCls);
    wrap.appendChild(row);
    if (n.children && n.children.length) {
      var kids = h('div', 't-children');
      n.children.forEach(function (c) { kids.appendChild(nodeRow(c)); });
      wrap.appendChild(kids);
      if (!wrap._open) kids.style.display = 'none';
      // 箭头区域 = 仅收展；其余行区域：有 sel 先选中（同目标时再收展），无 sel 直接收展
      var toggle = function (forceOpen) {
        var open = forceOpen != null ? forceOpen : kids.style.display === 'none';
        kids.style.display = open ? '' : 'none';
        ar.textContent = open ? '▾' : '▸';
        wrap._open = open;
      };
      row.onclick = function (ev) {
        if (ev && ev.stopPropagation) ev.stopPropagation();
        if (ev.target === ar) { toggle(); return; }
        if (n.sel) {
          var same = sel && sameSel(sel, n.sel);
          if (!same) { setSel(n.sel); return; }
          toggle();
          return;
        }
        toggle();
      };
    }
    return wrap;
  }
  function sameSel(a, b) {
    return a && b && a.kind === b.kind && a.rk === b.rk && a.passIdx === b.passIdx
      && a.w0 === b.w0 && a.w1 === b.w1
      && a.t0 === b.t0 && a.t1 === b.t1
      && a.spec === b.spec && a.specStep === b.specStep
      && !a.phase === !b.phase && a.layerJ === b.layerJ;
  }

  /** 当前选中所在 Prefill/Decode；点方块时收起另一组，使目标紧挨模型架构下方 */
  function selPhaseOf(seg) {
    if (!sel || sel.passIdx == null || !seg || !seg.passes) return null;
    if (sel.kind !== 'pass' && sel.kind !== 'layer') return null;
    var p = seg.passes[sel.passIdx];
    return (p && p.phase) || null;
  }

  /** whole：逐 chunk → 层单位叶子 + 前/后处理叶 */
  function wholeTree(rec, seg) {
    var rk = sel.rk; // 唯一 rank
    var root = [];
    var model = rec.model;
    // 前处理 / 后处理 / 整份文件
    var fs = [];
    if (rec.summary && rec.summary.preUs > 0) {
      fs.push({ label: '前处理', sub: U.fmtUs(rec.summary.preUs), sel: { rk: rk, kind: 'pre' }, bw: catColor('cast') });
    }
    if (rec.summary && rec.summary.postUs > 0) {
      fs.push({ label: '后处理 / 投机锚', sub: U.fmtUs(rec.summary.postUs), sel: { rk: rk, kind: 'post' }, bw: catColor('argmax') });
    }
    if (fs.length) {
      root.push({ label: '整模型边界', children: fs.concat([
        { label: '整份文件', sub: rec.ppPrefix ? '单卡' + ppCovTxt(rec) : '',
          sel: { rk: rk, kind: 'file' }, bw: '#8b949e' }
      ]) });
    } else {
      root.push({ label: '整份文件', sub: rec.ppPrefix ? '单卡' + ppCovTxt(rec) : '',
        sel: { rk: rk, kind: 'file' }, bw: '#8b949e' });
    }
    if (seg.mode !== 'layered') {
      root.push({ label: '无 HcPre/HcPost 层标记', sub: '退化视图', rowCls: 't1', subWarn: true });
      return root;
    }
    // 各 chunk → 按 Prefill/Decode 相位分组（算子名证据，models.js phaseHints 可配）：
    // Prefill 组内每个 chunk = chunked prefill 的一个 chunk（标 Chunk k）；DECODE 组内每个 chunk =
    // 一次自回归解码迭代（标 Decode k）；采样 chunk 与未标注相位 chunk 归「采样 / 未标注」组。
    // 全部 chunk 都无相位（旧配置/未知链）→ 保持平铺「chunk N」不动。
    var per = [];
    var phSeq = phaseSeqOf(seg.passes);
    var nPhased = 0, nPreTot = 0, nDecTot = 0;
    for (var qi = 0; qi < seg.passes.length; qi++) {
      var pq = seg.passes[qi];
      if (pq.sampling || passIsMtp(pq, seg)) continue;
      if (pq.phase) nPhased++;
      if (pq.phase === 'prefill') nPreTot++;
      if (pq.phase === 'decode') nDecTot++;
    }
    var bPre = [], bDec = [], bRest = [];
    var cPre = 0, cDec = 0;
    var lastModelNode = null;
    for (var pi = 0; pi < seg.passes.length; pi++) {
      var p = seg.passes[pi];
      var ws = passWindowsOf(seg, p);
      var units = unitsOf(ws);
      var rmeta = rec.passes && rec.passes[pi];
      var isPrimary = rmeta && rmeta.isPrimary;
      var grp = (!p.sampling && nPhased) ? p.phase : null; // 分组桶（无相位 chunk → rest）
      var phN = grp === 'prefill' ? ++cPre : (grp === 'decode' ? ++cDec : 0);
      var phTot = grp === 'prefill' ? nPreTot : (grp === 'decode' ? nDecTot : 0);
      var label = nPhased
        ? (phN ? ('Chunk ' + phN + '/' + phTot) : 'chunk ' + (pi + 1))
          + (p.sampling ? ' · 采样' : (isPrimary ? ' · 主模型' : ''))
        : 'chunk ' + (pi + 1) + (p.sampling ? ' · 采样' : (isPrimary ? ' · 主模型' : ''));
      var nMtp = mtpStepCount(seg, p);
      var sub = p.sampling ? (p.nWin + ' 采样窗 · ' + U.fmtUs(p.d)) : (units.length + ' 层 · ' + U.fmtUs(p.d));
      if (nMtp) sub += ' · MTP×' + nMtp;
      var pNode = {
        label: label, sub: sub,
        rowCls: nPhased ? null : 't1', // 分组时组名为节头、chunk 行降为普通行；平铺保持节头
        // 平铺（无相位）时保留相位 tag；分组时组名已表达相位，不再重复打 tag
        tag: (!nPhased && !p.sampling && p.phase) ? phaseTagOf(p.phase, phSeq[pi]) : null,
        closed: !isPrimary && !(sel && sel.kind !== 'file' && sel.passIdx === pi), // 默认只展开主 chunk；当前选中所在 chunk 保持展开
        children: [],
        sel: { rk: rk, kind: 'pass', passIdx: pi }
      };
      if (passIsMtp(p, seg)) {
        // 未并入主 chunk 的残余 MTP（文件开头投机等）挂到上一 Prefill/Decode
        if (lastModelNode) attachMtpKids(lastModelNode, seg, p, pi, rk);
        else bRest.push(pNode);
        continue;
      }
      if (p.sampling) {
        // 采样窗逐窗列出（未打 MTP 标的草稿链 / 其它采样）
        for (var w = p.winLo; w <= p.winHi; w++) {
          var ww = seg.windows[w];
          var wNode = {
            label: '采样窗 ' + (w - p.winLo + 1),
            sub: U.fmtUs(ww.e - ww.s) + (ww.kind ? ' · ' + winKindName(ww) : ''),
            sel: { rk: rk, kind: 'layer', passIdx: pi, w0: ww.k, w1: null },
            bw: catColor('marker')
          };
          pNode.children.push(wNode);
        }
        if (!pNode.children.length) pNode.children.push({ label: '（空采样 chunk）' });
      } else {
        // 单卡 PP 末段分片：本地单位 j → 全局层号 total-L+j（前缀分片偏移 0）
        var lOff = ppLayerOff(rec, units.length);
        var nShow = units.length > TREE_CAP ? TREE_CAP : units.length;
        for (var j = 0; j < nShow; j++) {
          var u = units[j];
          var dur = unitDur(u);
          var isPair = !!u.w1;
          var g = j + 1 + lOff;
          var col = unitColors(model, g, u);
          // 类型标注：LA/FA → GDN+FFN / GQA+FFN（或 MoE）；未知模型用窗 la/fa
          var tagTxt = layerTagTxt(col, u, isPair);
          var n = {
            label: ((isPair || u.w0.role === 'single') ? '层 ' + g : '窗 ' + g),
            tag: tagTxt,
            sub: U.fmtUs(dur),
            bw: col.c1, bw2: col.c2,
            sel: { rk: rk, kind: 'layer', passIdx: pi, w0: u.w0.k, w1: u.w1 ? u.w1.k : null, layerJ: g }
          };
          if (isPair) {
            // 每层可展开出注意半层（层型专属名，如 LinearAttention）+ FFN/MoE 阶段两行
            n.closed = !(sel && sel.kind === 'layer' && sel.passIdx === pi && sel.layerJ === g);
            n.children = phaseRowsOf(model, u, { rk: rk, passIdx: pi, layerJ: g });
          }
          pNode.children.push(n);
        }
        if (units.length > TREE_CAP) {
          pNode.children.push({ label: '…（共 ' + units.length + ' 层，仅显示前 ' + TREE_CAP + '）' });
        }
      }
      attachMtpKids(pNode, seg, p, pi, rk);
      lastModelNode = pNode;
      if (grp === 'prefill') bPre.push(pNode);
      else if (grp === 'decode') bDec.push(pNode);
      else bRest.push(pNode);
      per.push(pNode);
    }
    // 分组渲染：含相位证据 → Prefill / Decode / 采样·未标注（投机挂在所属 chunk 下）
    if (nPhased) {
      var groups = [];
      var selPh = selPhaseOf(seg);
      if (bPre.length) groups.push({
        label: 'Prefill（' + bPre.length + ' chunk · 分块预填充）', rowCls: 't1',
        closed: selPh === 'decode', children: bPre });
      if (bDec.length) groups.push({
        label: 'Decode（' + bDec.length + ' chunk · 自回归解码）', rowCls: 't1',
        closed: selPh === 'prefill', children: bDec });
      if (bRest.length) groups.push({
        label: '采样 / 未标注（' + bRest.length + ' chunk）', rowCls: 't1', closed: true, children: bRest });
      root.push({ label: 'chunk 序列（' + seg.passes.length + '）', rowCls: 't1', children: groups });
    } else {
      root.push({ label: 'chunk 序列（' + seg.passes.length + '）', rowCls: 't1', children: per });
    }
    return root;
  }

  /** run：stage →（该卡 chunk → 层叶子） */
  /** rank 目录名 → 短卡名（省略恒定的 dp/pp/dcp 段）：'dp0_pp0_tp1_dcp0_ep1_rank1_x'
   *  → 'tp1·ep1·rank1'；非 rank 命名目录原样返回 */
  function cardNameOf(dir) {
    var mx = /^dp(\d+)_pp(\d+)_tp(\d+)_dcp(\d+)_ep(\d+)_rank(\d+)_/.exec(dir || '');
    return mx ? ('tp' + mx[3] + '·ep' + mx[5] + '·rank' + mx[6]) : (dir || '?');
  }
  function rankDirOf(rec, key) {
    var r = (rec.ranks || []).filter(function (x) { return x.key === key; })[0];
    return r ? r.dir : key;
  }
  /** stage 内各卡的并行轴（目录坐标中取值数 >1 的轴，按 dp/tp/ep 序） */
  function parallelAxesOf(ranks) {
    var vals = { dp: {}, tp: {}, ep: {} };
    ranks.forEach(function (r) {
      vals.dp[r.dp || 0] = true; vals.tp[r.tp || 0] = true; vals.ep[r.ep || 0] = true;
    });
    var out = [];
    ['dp', 'tp', 'ep'].forEach(function (a) { if (Object.keys(vals[a]).length > 1) out.push(a); });
    return out;
  }
  function runTree(rec, segsByKey) {
    var root = [];
    var first = rec.ranks.find(function (rank) { return segsByKey.has(rank.key); });
    root.push({
      label: '总览', children: first ? [
        { label: '整份文件 · ' + first.dir, sub: rec.layers ? rec.layers + ' 层' : '',
          sel: { rk: first.key, kind: 'file' }, bw: '#8b949e' }
      ] : []
    });
    rec.stages.forEach(function (st, so) {
      var seg = segsByKey.get(st.repKey);
      var rep = (rec.ranks || []).filter(function (r) { return r.key === st.repKey; })[0];
      // 层标签基准：非 weak 时 stage 切片对应全局层号 [lo..hi]（1 起），chunk 内第 j 单位 → 全局 lo+j
      var lo = (st.layerRange && st.layerRange[0] > 0 && rec.confidence !== 'weak') ? st.layerRange[0] : 0;
      var hi = lo ? st.layerRange[1] : 0;
      var cards = rec.ranks.filter(function (rank) { return rank.pp === st.pp; });
      if (!cards.length && rep) cards = [rep];
      var okN = cards.filter(function (rank) { return segsByKey.has(rank.key); }).length;
      var repName = rep ? cardNameOf(rep.dir) : '单卡';
      // 单 stage = 无 PP 切分（仅 tp/ep 并行副本）→ 不冠 pp 前缀；多 stage 保留 pp 区分
      var noPp = (rec.stages || []).length === 1;
      var sNode = {
        // 多卡 stage（如 4 卡 tp 副本）：节点名直接给出卡数，代表卡移入 sub 与「卡」组
        label: noPp
          ? (st.nRank > 1 ? st.nRank + ' 卡并行' : repName)
          : ('pp' + st.pp + (st.nRank > 1 ? ' · ' + st.nRank + ' 卡并行' : ' · ' + repName)),
        sub: lo ? ('层 ' + lo + '-' + hi) : (st.modalLayers ? st.modalLayers + ' 层' : ''),
        title: rep ? rep.dir : null,
        closed: so > 0, // 默认展开首个 stage
        rowCls: 't1', children: []
      };
      if (st.nRank > 1 && rep) sNode.sub = (sNode.sub ? sNode.sub + ' · ' : '') + '代表 ' + repName;
      if (okN < st.nRank) sNode.sub = (sNode.sub ? sNode.sub + ' · ' : '') + okN + '/' + st.nRank + ' 卡成功';
      if (st.commOnly) { sNode.label += '（通信卡）'; sNode.subWarn = true; }
      // 「卡」组：该 stage 全部 rank 逐卡可见（并行副本不再被折叠成单卡目录名），
      // 各卡可点选（file 作用域 → 条带/统计切换到该卡）；失败卡灰显且不可选
      if (cards.length > 1 || (!rep && cards.length)) {
        var axes = parallelAxesOf(cards);
        var cg = {
          label: '卡（' + cards.length + '）',
          sub: axes.length ? axes.join('/') + ' 并行副本' : '同层副本',
          children: []
        };
        cards.forEach(function (r) {
          var sg2 = segsByKey.get(r.key);
          cg.children.push({
            label: cardNameOf(r.dir),
            tag: r.key === st.repKey ? '代表' : null,
            sub: r.err ? '解析失败' : (sg2 ? (sg2.mode === 'layered' ? '分层' : '无标记') : '—'),
            subWarn: !!r.err,
            title: r.dir,
            sel: sg2 ? { rk: r.key, kind: 'file', st: st.pp } : null
          });
        });
        sNode.children.push(cg);
      }
      if (seg && seg.mode === 'layered') {
        var mpis = modelPassIndexes(seg);
        var phSeq2 = phaseSeqOf(mpis.map(function (i2) { return seg.passes[i2]; }));
        var nPre2 = 0, nDec2 = 0;
        for (var kc = 0; kc < mpis.length; kc++) {
          var phc = seg.passes[mpis[kc]].phase;
          if (phc === 'prefill') nPre2++;
          else if (phc === 'decode') nDec2++;
        }
        // chunk 按相位分组（Prefill 组内标 Chunk k / Decode 组内标 Decode k；与 whole
        // chunk 序列同规则）；全部无相位 → 平铺 chunk N（旧配置零改动）
        var kPre = [], kDec = [], kRest = [];
        for (var k = 0; k < mpis.length; k++) {
          var pi = mpis[k];
          var p = seg.passes[pi];
          var ws = passWindowsOf(seg, p);
          var units = unitsOf(ws);
          var grp2 = p.phase || null;
          var kNode = {
            label: grp2 === 'prefill' ? ('Chunk ' + phSeq2[k] + '/' + nPre2)
              : grp2 === 'decode' ? ('Chunk ' + phSeq2[k] + '/' + nDec2)
              : 'chunk ' + (k + 1),
            sub: units.length + ' 层 · ' + U.fmtUs(p.d) +
              (mtpStepCount(seg, p) ? ' · MTP×' + mtpStepCount(seg, p) : '') +
              ' · Chunk ' + (k + 1) + '/' + mpis.length,
            closed: k > 0 && !(sel && sel.passIdx === pi),
            sel: { rk: st.repKey, kind: 'pass', passIdx: pi, st: st.pp, chunkK: k + 1 },
            children: []
          };
          var nShowR = units.length > TREE_CAP ? TREE_CAP : units.length;
          for (var j = 0; j < nShowR; j++) {
            var u = units[j];
            var g = lo ? (lo + j) : (j + 1); // 全局层号（展示 + 层型标注用）
            var col = unitColors(rec.model, g, u);
            var isPair = !!u.w1;
            var ln = {
              label: ((isPair || u.w0.role === 'single') ? '层 ' + g : '窗 ' + g),
              tag: layerTagTxt(col, u, isPair),
              sub: U.fmtUs(unitDur(u)),
              bw: col.c1, bw2: col.c2,
              sel: { rk: st.repKey, kind: 'layer', passIdx: pi, w0: u.w0.k, w1: u.w1 ? u.w1.k : null,
                     st: st.pp, chunkK: k + 1, layerJ: g }
            };
            if (isPair) {
              ln.closed = !(sel && sel.kind === 'layer' && sel.passIdx === pi && sel.layerJ === g);
              ln.children = phaseRowsOf(rec.model, u, {
                rk: st.repKey, passIdx: pi, st: st.pp, chunkK: k + 1, layerJ: g
              });
            }
            kNode.children.push(ln);
          }
          if (units.length > TREE_CAP) {
            kNode.children.push({ label: '…（共 ' + units.length + ' 层，仅显示前 ' + TREE_CAP + '）' });
          }
          attachMtpKids(kNode, seg, p, pi, st.repKey);
          if (grp2 === 'prefill') kPre.push(kNode);
          else if (grp2 === 'decode') kDec.push(kNode);
          else kRest.push(kNode);
        }
        if (kPre.length || kDec.length) {
          var selPh2 = selPhaseOf(seg);
          if (kPre.length) sNode.children.push({
            label: 'Prefill（' + kPre.length + ' · 分块预填充）', rowCls: 't1',
            closed: selPh2 === 'decode', children: kPre });
          if (kDec.length) sNode.children.push({
            label: 'Decode（' + kDec.length + ' · 自回归解码）', rowCls: 't1',
            closed: selPh2 === 'prefill', children: kDec });
          if (kRest.length) sNode.children.push({
            label: '其他 chunk（' + kRest.length + '）', rowCls: 't1', children: kRest });
        } else {
          kRest.forEach(function (kn) { sNode.children.push(kn); });
        }
      } else {
        sNode.children.push({ label: '（该卡解析无层标记）', subWarn: true });
      }
      root.push(sNode);
    });
    return root;
  }

  /** 从架构图点击定位时：把目标层所在的祖先链展开（stage/chunk/层保持可见） */
  function openToPath(list, target) {
    function walk(nodes) {
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        if (n.sel && sameSel(n.sel, target)) return true;
        if (n.children && n.children.length && walk(n.children)) {
          n.closed = false;
          return true;
        }
      }
      return false;
    }
    if (target) walk(list);
  }

  function renderTree() {
    var tree = $('tree'); clear(tree);
    var rec = vm.rec;
    var segsByKey = vm.segs;
    var nodes;
    if (rec.form === 'whole') {
      var seg0 = segsByKey.get(rec.ranks[0].key);
      nodes = wholeTree(rec, seg0);
    } else {
      nodes = runTree(rec, segsByKey);
    }
    // 树顶层汇总
    var head = [];
    var modelTxt = rec.model
      ? (rec.model.id + ' · ' + rec.layers + ' 层' + (rec.ppPrefix
          ? '（单卡' + (rec.ppPrefix.tail ? '末段' : '') + '分片 ' + ppCovTxt(rec) + '）' : ''))
      : '未知模型（实测 ' + rec.layers + ' 层）';
    head.push({ label: modelTxt, rowCls: 't1', sub: rec.form === 'run' ? 'run' : 'whole' });
    nodes.forEach(function (n) { head.push(n); });
    // 点选层/阶段/chunk 后重绘：沿选中节点展开祖先，避免 MoE 阶段被收进折叠里看起来像跳到下一层
    if (sel) openToPath(head, sel);
    head.forEach(function (n) { tree.appendChild(nodeRow(n)); });
    var hw = $('treeHint');
    hw.textContent = (rec.form === 'run' ? '卡 → chunk → 层' : '层 / 前/后处理 / chunk');
    var selRow = tree.querySelector('.t-row.sel');
    if (selRow && selRow.scrollIntoView) selRow.scrollIntoView({ block: 'nearest' });
    renderArch();
  }

  /* ---------------- 模块耗时画像 + 架构示意图 + 模块汇总条 ---------------- */
  /* 展示元信息（渲染顺序即此表顺序；实际按耗时降序排布，最高者高亮） */
  var MOD_DEFS = [
    { key: 'SWA',   label: 'SWA 注意',  cat: 'SWA' },
    { key: 'C4A',   label: 'C4A 注意',  cat: 'C4A' },
    { key: 'C128A', label: 'C128A 注意', cat: 'C128A' },
    { key: 'Dense', label: 'Dense 层',  cat: 'Dense' },
    { key: 'DSA',   label: 'DSA 注意',  cat: 'DSA' },
    { key: 'SFA',   label: 'SFA 注意',  cat: 'SFA' },
    { key: 'LA',    label: 'LA 线性注意', cat: 'LA' },
    { key: 'FA',    label: 'FA 全注意', cat: 'FA' },
    { key: 'SA',    label: 'SA 稀疏注意', cat: 'SA' },
    { key: 'attn?', label: '注意(未知)', cat: 'other' },
    { key: 'MoE',   label: 'MoE 阶段',  cat: 'MoE' },
    { key: 'FFN',   label: 'FFN 阶段',  cat: 'MoE' },
    { key: 'gap',   label: '窗间/未归属', cat: 'other' },
    { key: 'pre',   label: '前处理',    cat: 'cast' },
    { key: 'post',  label: '后处理',    cat: 'argmax' }
  ];
  function modColor(key) {
    for (var i = 0; i < MOD_DEFS.length; i++) if (MOD_DEFS[i].key === key) return catColor(MOD_DEFS[i].cat);
    return catColor('other');
  }
  /** 模块标签：Dense 模型（Qwen3.5-27B）的 MoE 键显示为 FFN 阶段 */
  function modLabelOf(key, label) {
    return key === 'MoE' ? moeLabel() : label;
  }
  /** 利用率 ratio 列族色（HSL 色相）：aic_*（cube 核引擎族）统一暖橙、aiv_*
   * （vector 核引擎族）统一冷青 —— 专用于看 cube / vector 核利用率；单元格底色
   * ∝ 占比、表头同色淡染、行内占比最高者实底加亮。 */
  var RATIO_HUE = { aic: 10, aiv: 195 };
  function isRatioKey(k) { return typeof k === 'string' && k.slice(-6) === '_ratio'; }
  function ratioHue(key) {
    return key.indexOf('aiv_') === 0 ? RATIO_HUE.aiv
      : key.indexOf('aic_') === 0 ? RATIO_HUE.aic : 300;
  }
  /** ratio 值归一化占比（实测 0–1 或 0–100 两域） */
  function ratioNorm(v) { return v > 1 ? v / 100 : v; }
  /** 统计表 ratio 单元格着色：分色底 ∝ 占比；top=该行占比最高 → 实底加亮 */
  function paintRatio(td, key, v, top) {
    var hh = ratioHue(key);
    if (top) {
      td.classList.add('ut', 'top');
      td.style.background = 'hsla(' + hh + ',90%,58%,.95)';
    } else {
      td.classList.add('ut');
      var rn = ratioNorm(v);
      td.style.background = 'hsla(' + hh + ',80%,62%,'
        + (0.07 + 0.55 * Math.min(1, Math.max(0, rn))).toFixed(3) + ')';
    }
  }
  /** 窗 → 模块桶：MoE 窗 → MoE；注意窗 → 模型库层型（未知 → attn?）。
   *  kind 未识别时按「层 = 注意力半层 + MoE 半层」架构假设（order 1 = 后半窗）。 */
  function windowKeyOf(model, g, w, order) {
    if (w && w.kind === 'moe') return isFfnHalf(w) ? 'FFN' : 'MoE';
    var ty = modelLayerType(model, g);
    if (w && w.kind === 'attn') return ty || 'attn?';
    if (!w || !model) return 'attn?';
    return ty ? (order === 1 ? 'MoE' : ty) : 'attn?';
  }
  /** 单 chunk 扫描 rows：行 start∈[wins[w].s, wins[w].e) 记入对应窗；窗内扫描采用
   *  指针推进（rows 按时间升序的实测形态；乱序行回退窗口再比对兜底）。 */
  function busyOnWindows(seg, wins) {
    var per = [], i;
    for (i = 0; i < wins.length; i++) per.push(0);
    if (!seg.rows || seg.rows.length < 2 || !wins.length) return per;
    var map = seg.map, minStart = seg.minStart || 0, n = wins.length;
    var idx = 0;
    for (i = 1; i < seg.rows.length; i++) {
      var row = seg.rows[i];
      if (!row) continue;
      var v = g.PA.csv.num(map.get(row, 'start'));
      if (v === null) continue;
      var s = v - minStart;
      var dur = g.PA.csv.num(map.get(row, 'dur'));
      if (dur === null || dur <= 0) continue;
      while (idx > 0 && idx < n && s < wins[idx].s) idx--;  // 乱序兜底：回退
      while (idx < n && s >= wins[idx].e) idx++;            // 越过当前窗
      if (idx < n && s >= wins[idx].s) per[idx] += dur;
    }
    return per;
  }
  /** 构建「模块耗时画像」（缓存于 vm._prof）。数据不齐返回 null（调用方占位）。
   * whole：主模型 chunk 窗内算子 Σ Duration + 前处理 + 后处理(至投机锚)；gap = 主模型内
   * 未落窗行；主模型结束锚之后的投机解码行不计量（次数另计）。
   * run：各 stage 全部 chunk（chunk，代表卡）窗内 Σ 相加 → 全局层号模块（跨卡非同一
   * 时间轴）；整体 = Σ 全部 chunk，另按 chunk k 单列汇总（stage chunk 号不齐按实有相加）。 */
  function profileRowsReady() {
    var rec = vm.rec;
    if (rec.form === 'whole') {
      var s0 = vm.segs.get(rec.ranks[0].key);
      if (!s0) return false;                    // seg 未就绪 → 占位等待
      if (s0.mode !== 'layered') return true;   // 无层结构 → 交给 buildProfile 判死
      return !!(s0.rows && s0.rows.length > 1);
    }
    // run：每个参与统计的 stage（有代表卡）需完整行；无层结构 stage 不阻塞
    for (var i = 0; i < rec.stages.length; i++) {
      var st = rec.stages[i];
      if (!st.repKey) continue;
      var sg = vm.segs.get(st.repKey);
      if (!sg) return false;
      if (sg.mode !== 'layered') continue;
      if (!sg.rows || sg.rows.length < 2) return false;
    }
    return true;
  }
  function buildProfile() {
    var rec = vm.rec;
    var model = rec.model;
    var modUs = {}, modN = {};
    var perLayer = new Array((rec.layers || 0) + 1);
    var total = 0, pre = 0, post = 0, gap = 0;
    for (var mi = 0; mi < perLayer.length; mi++) perLayer[mi] = 0;
    function addInto(mu, mn, key, us, cnt) {
      if (!(key in mu)) { mu[key] = 0; mn[key] = 0; }
      mu[key] += us; mn[key] += cnt;
    }
    function addMod(key, us, cnt) { addInto(modUs, modN, key, us, cnt); }
    function scan(seg, passIdx, gBase /* 该 chunk 首个单位全局层号或 0=本地序号 */, loUsed,
                  cMod, cN /* 可选：分 chunk 累计桶（与整体桶同步写入） */) {
      var pass = seg.passes[passIdx];
      var ws = passWindowsOf(seg, pass);
      if (!ws.length) return { firstE: 0, firstS: 0, busySum: 0 };
      var us = unitsOf(ws);
      var wl = [], gl = [], ol = [];
      us.forEach(function (u, j) {
        var g = loUsed ? (gBase + j) : (j + 1);
        wl.push(u.w0); gl.push(g); ol.push(0);
        if (u.w1) { wl.push(u.w1); gl.push(g); ol.push(1); }
      });
      var per = busyOnWindows(seg, wl);
      var busySum = 0;
      for (var i2 = 0; i2 < wl.length; i2++) {
        var busy = per[i2];
        if (!busy) continue;
        busySum += busy;
        var key = windowKeyOf(model, gl[i2], wl[i2], ol[i2]);
        addMod(key, busy, 1);
        if (cMod) addInto(cMod, cN, key, busy, 1);
        if (gl[i2] <= rec.layers) perLayer[gl[i2]] += busy;
      }
      return { firstE: ws[ws.length - 1].e, firstS: ws[0].s, busySum: busySum };
    }
    if (rec.form === 'whole') {
      var s0 = vm.segs.get(rec.ranks[0].key);
      if (!s0 || s0.mode !== 'layered' || !s0.passes.length) return null;
      var pi = rec.primaryIdx != null ? rec.primaryIdx : 0;
      var p0 = s0.passes[pi];
      if (!p0) return null;
      // 层号基准：末段分片 → 全局 total-L+1 起（模块归类/逐层繁忙同口径），其余 1 起
      var gBase = (rec.ppPrefix && rec.ppPrefix.tail)
        ? (rec.ppPrefix.total - rec.ppPrefix.layers + 1) : 1;
      var mpis = modelPassIndexes(s0);
      if (!mpis.length) mpis = [pi];
      var span = { firstE: 0, firstS: 0, busySum: 0 };
      var chunksW = [];
      for (var ci = 0; ci < mpis.length; ci++) {
        var cMod = {}, cN = {};
        var sp = scan(s0, mpis[ci], gBase, true, cMod, cN);
        if (mpis[ci] === pi) span = sp;
        var ph = (s0.passes[mpis[ci]] || {}).phase || null;
        if (Object.keys(cMod).length) {
          chunksW.push({
            k: ci + 1, phase: ph, modUs: cMod, modN: cN,
            sel: { rk: rec.ranks[0].key, kind: 'pass', passIdx: mpis[ci], chunkK: ci + 1 }
          });
        }
      }
      if (!span.firstE) return null;              // 主 chunk 无层窗 → 无法按层汇总
      var mk = rec.summary || {};
      var mStart = mk.modelStartUs, mEnd = mk.modelEndUs;
      if (mStart == null || mEnd == null) return null;
      // 前/后处理与主模型内未落窗行（gap）：一次扫描补齐
      var map = s0.map, minStart = s0.minStart || 0;
      var mainT = 0;
      for (var ri = 1; ri < s0.rows.length; ri++) {
        var row = s0.rows[ri];
        if (!row) continue;
        var vv = g.PA.csv.num(map.get(row, 'start'));
        if (vv === null) continue;
        var s2 = vv - minStart;
        var dd = g.PA.csv.num(map.get(row, 'dur'));
        if (dd === null || dd <= 0) continue;
        if (s2 < mStart) pre += dd;                          // 前处理段
        else if (s2 < span.firstE) mainT += dd;              // 主模型首窗前的行 + 各窗间隙行
        else if (s2 < mEnd) post += dd;                      // 后处理段（至投机锚）
      }
      var gap = Math.max(0, mainT - span.busySum);
      var aux = chunksW.length <= 1; // 多 Prefill/Decode 时顶栏只展示模块合计，前/后处理留给主 chunk
      return {
        whole: true, layers: rec.layers,
        modUs: modUs, modN: modN, perLayer: perLayer,
        pre: aux ? pre : 0, post: aux ? post : 0, gap: aux ? gap : 0,
        specN: mk.specCount || 0,
        total: 0, chunks: chunksW.length > 1 ? chunksW : undefined
      };
    }
    // run：整体 = 全部 chunk跨 stage 代表卡 Σ；再逐 chunk 单独累计
    // （chunk k = 各 stage 第 k 个 chunk 相加，对应同一全局层序；stage 缺该 chunk 号时跳过）
    if (rec.confidence === 'weak') return null;
    var stSets = [];                          // 参与统计的 stage（含模型 chunk 下标序列）
    for (var si = 0; si < rec.stages.length; si++) {
      var st = rec.stages[si];
      if (!st.repKey || !st.layerRange || st.layerRange[0] <= 0) continue;
      var sg = vm.segs.get(st.repKey);
      if (!sg || sg.mode !== 'layered') continue;
      var mpis = modelPassIndexes(sg);
      if (!mpis.length) continue;
      stSets.push({ st: st, sg: sg, mpis: mpis });
    }
    var kMax = 0;
    stSets.forEach(function (sc) { if (sc.mpis.length > kMax) kMax = sc.mpis.length; });
    var chunks = [];
    for (var ck = 1; ck <= kMax; ck++) {
      var cMod = {}, cN = {}, sel1 = null, ph1 = null;
      stSets.forEach(function (sc) {
        if (ck > sc.mpis.length) return;      // 该 stage 无此 chunk 号（chunk 数不齐）
        scan(sc.sg, sc.mpis[ck - 1], sc.st.layerRange[0], true, cMod, cN);
        if (!ph1) ph1 = (sc.sg.passes[sc.mpis[ck - 1]] || {}).phase || null;
        if (!sel1) sel1 = { rk: sc.st.repKey, passIdx: sc.mpis[ck - 1], st: sc.st.pp, chunkK: ck };
      });
      if (sel1 && Object.keys(cMod).length) chunks.push({ k: ck, phase: ph1, modUs: cMod, modN: cN, sel: sel1 });
    }
    return {
      whole: false, layers: rec.layers,
      modUs: modUs, modN: modN, perLayer: perLayer,
      pre: 0, post: 0, gap: 0, specN: 0,
      total: 0, chunks: chunks
    };
  }
  function ensureProfile() {
    if (!vm) return null;
    if (vm._prof) return vm._prof;
    if (vm._profDead) return null;
    if (!profileRowsReady()) return null;      // 算子明细未齐 → 占位
    var p = buildProfile();
    if (p) { vm._prof = p; return p; }
    vm._profDead = true;                       // 结构上不可汇总
    return null;
  }

  /** #2 模型架构示意图（最左列顶部）：每层 1 格按注意类型上色，点击定位到树对应层 */
  function layerTargetSel(g) {
    var rec = vm.rec;
    if (rec.form === 'whole') {
      var s0 = vm.segs.get(rec.ranks[0].key);
      if (!s0 || s0.mode !== 'layered' || !s0.passes.length) return null;
      var pi = rec.primaryIdx != null ? rec.primaryIdx : 0;
      var ws = passWindowsOf(s0, s0.passes[pi]);
      var us = unitsOf(ws);
      // 末段分片：可点层号 = 全局 [total-L+1, total]（前缀分片偏移 0）
      var lOff = ppLayerOff(rec, us.length);
      if (g < 1 + lOff || g > us.length + lOff) return null;
      var u0 = us[g - 1 - lOff];
      return { rk: rec.ranks[0].key, kind: 'layer', passIdx: pi,
               w0: u0.w0.k, w1: u0.w1 ? u0.w1.k : null, layerJ: g };
    }
    for (var si = 0; si < rec.stages.length; si++) {
      var st = rec.stages[si];
      if (!st.repKey || !st.layerRange || st.layerRange[0] <= 0) continue;
      var lo = st.layerRange[0], hi = st.layerRange[1];
      if (g < lo || g > hi) continue;
      var sg = vm.segs.get(st.repKey);
      if (!sg || sg.mode !== 'layered') return null;
      var mpi = modelPassIndexes(sg);
      if (!mpi.length) return null;
      var ws2 = passWindowsOf(sg, sg.passes[mpi[0]]);
      var us2 = unitsOf(ws2);
      var j = g - lo;
      if (j < 0 || j >= us2.length) return null;
      var u1 = us2[j];
      return { rk: st.repKey, kind: 'layer', passIdx: mpi[0],
               w0: u1.w0.k, w1: u1.w1 ? u1.w1.k : null,
               st: st.pp, chunkK: 1, layerJ: g };
    }
    return null;
  }
  /** 层格单行占用（min-width 2px + gap 3px + 跨类型额外缝，C4A/C128A 交替不加缝） */
  function archTypeGap(a, b) {
    if (!a || !b || a === b) return 0;
    if ((a === 'C4A' && b === 'C128A') || (a === 'C128A' && b === 'C4A')) return 0;
    return 3;
  }
  function archSpanPx(cells, lo, hi) {
    var n = hi - lo;
    if (n <= 0) return 0;
    var w = n * 2 + (n - 1) * 3;
    for (var i = lo + 1; i < hi; i++) w += archTypeGap(cells[i - 1].ty, cells[i].ty);
    return w;
  }
  /** 左列装不下就换行：现有模型与以后新增模型同一规则，不按模型名特判 */
  function archRowCount(cells, availPx) {
    var n = cells.length;
    if (!n) return 1;
    // 左列内容宽约 272px；量到更窄则按实宽。更宽也不放宽单行上限，避免 48 层
    // Qwen（LA/FA 跨类型缝）撑出方框。
    var budget = 272;
    if (availPx > 40 && availPx < budget) budget = availPx;
    if (archSpanPx(cells, 0, n) <= budget) return 1;
    var rows;
    for (rows = 2; rows <= 4; rows++) {
      var cols = Math.ceil(n / rows);
      var ok = true;
      for (var r = 0; r < rows; r++) {
        var lo = r * cols;
        if (lo >= n) break;
        var hi = Math.min(n, lo + cols);
        if (archSpanPx(cells, lo, hi) > budget) { ok = false; break; }
      }
      if (ok) return rows;
    }
    return 4;
  }
  function renderArch() {
    var rec = vm && vm.rec;
    var box = $('archBox'), arch = $('arch'), meta = $('archMeta'), note = $('archNote');
    clear(arch); clear(note);
    var show = !!(rec && rec.layers > 0 && !(rec.mode === 'degraded')
                  && rec.confidence !== 'weak' && rec.model);
    if (!show) { box.style.display = 'none'; return; }
    box.style.display = '';
    var model = rec.model;
    var countBy = {};
    var cells = [];
    for (var g = 1; g <= rec.layers; g++) {
      var ty = modelLayerType(model, g);
      countBy[ty || '?'] = (countBy[ty || '?'] || 0) + 1;
      var tgt = layerTargetSel(g);
      cells.push({ g: g, ty: ty, tgt: tgt });
    }
    meta.textContent = model.id + ' · ' + rec.layers + ' 层' + (rec.ppPrefix
      ? ' · 单卡 PP ' + (rec.ppPrefix.tail ? '末段' : '') + '分片（' + ppCovTxt(rec) + '）' : '');
    // 计数行（结构来源）
    var parts = [];
    ['SWA', 'C4A', 'C128A', 'Dense', 'DSA', 'SFA', 'LA', 'FA', 'SA'].forEach(function (k) {
      if (countBy[k]) parts.push(k + '×' + countBy[k]);
    });
    if (!parts.length) parts.push('注意结构未知');
    note.appendChild(document.createTextNode(parts.join(' · ') +
      (countBy['Dense'] ? ' · Dense 层为整层单窗，其余每层含注意+MoE 两阶段'
        : rec.model && rec.model.id === 'A5-Step'
          ? ' · 11×(DSA×3+SFA)+DSA×3 · DSA=注意+FFN，SFA=注意+MoE'
        : (countBy['SFA'] || countBy['DSA']) && rec.model && rec.model.id === 'GLM5.2'
          ? ' · 前 3 层 DSA+FFN，其后 SFA/DSA+MoE（Indexer+SFA 周期）'
        : (countBy['LA'] || countBy['FA']) ? (isDenseModel() ? ' · 每层含注意+FFN 两阶段' : ' · 每层含注意+MoE 两阶段')
        : ' · 每层含注意力+MoE 两阶段') +
      (rec.ppPrefix ? ' · 淡格 = 本卡未覆盖层（单卡 PP 分片，共 ' + (rec.layers - rec.ppPrefix.layers) + ' 层）' : '') +
      (rec.summary && rec.summary.moeForm ? ' · MoE 形态 ' + moeFormLabel(rec.summary.moeForm) : '')));
    var selG = (sel && sel.kind === 'layer' && sel.layerJ > 0) ? sel.layerJ : 0;
    /* 溢出防护：按左列实宽与层格最小宽/缝计算，装不下即网格多行均分（层序逐行）。
     * 旧阈值 `>48` 把恰好 48 层（Qwen3.5-27B/122B）留在单行，LA/FA 跨类型缝会撑出左列。 */
    arch.classList.remove('multi');
    arch.style.gridTemplateColumns = '';
    var avail = 0;
    try { avail = arch.clientWidth || 0; } catch (e1) { avail = 0; }
    var archRows = archRowCount(cells, avail);
    if (archRows > 1) {
      arch.classList.add('multi');
      arch.style.gridTemplateColumns = 'repeat(' + Math.ceil(cells.length / archRows) + ', 1fr)';
    }
    var prevTy = null;
    var p = ensureProfile() || null;
    cells.forEach(function (c) {
      // PP 分片未覆盖层（无点击目标且超出分片范围）→ 'na' 淡显；其余无目标层 'no'
      var nac = rec.ppPrefix && !c.tgt;
      var el = h('div', 'arch-cell' + (c.g === selG ? ' on' : '') + (c.tgt ? '' : (nac ? ' na' : ' no')));
      el.style.background = tyColorOf(c.ty) || catColor('other');
      // 结构分组间隔：仅在跨类型段（SWA 段结束 / 未知段）留缝，C4A/C128A 交替不留缝
      if (prevTy && c.ty && prevTy !== c.ty &&
          !((c.ty === 'C4A' && prevTy === 'C128A') || (c.ty === 'C128A' && prevTy === 'C4A'))) {
        el.style.marginLeft = '3px';
      }
      var tip = '层 ' + c.g + (c.ty === 'Dense' ? ' · Dense 稠密层（整层单窗）'
        : c.ty === 'LA' ? ' · LA 线性注意（GDN）'
        : c.ty === 'FA' ? ' · FA 全注意（GQA）'
        : c.ty === 'SA' ? ' · SA 稀疏注意（MoE 层，SparseAttention）'
        : c.ty === 'SFA' && rec.model && rec.model.id === 'A5-Step'
          ? ' · SFA 稀疏注意+MoE（sparse_attn_prefill + indexer）'
        : c.ty === 'DSA' && rec.model && rec.model.id === 'A5-Step'
          ? ' · DSA 全注意+FFN（FusedInferAttentionScore）'
        : c.ty === 'SFA' ? ' · SFA 稀疏闪注（无 Indexer）'
        : c.ty === 'DSA' && rec.model && rec.model.id === 'GLM5.2'
          ? (c.g <= 3 ? ' · DSA+FFN（LightningIndexer + SparseFlashAttention）'
            : ' · Indexer+SFA+MoE')
        : c.ty ? ' · ' + c.ty + ' 注意' : ' · 注意(未知)');
      if (p && p.perLayer && p.perLayer[c.g]) tip += ' · 算子繁忙 ' + U.fmtUs(p.perLayer[c.g]);
      el.title = tip + (c.tgt ? '（点击定位）' : nac ? '（本卡未覆盖：单卡 PP 分片）' : '');
      el.onclick = function () {
        if (!c.tgt) return;
        var t = JSON.parse(JSON.stringify(c.tgt));
        t.src = 'arch';
        setSel(t);
      };
      arch.appendChild(el);
      prevTy = c.ty;
    });
  }

  /** 模块分层耗时汇总上方：Prefill/Decode 方块导航（点选 → 左树展开该 chunk） */
  function phaseNavItems() {
    var rec = vm && vm.rec;
    if (!rec || !vm.segs) return [];
    var rk, seg, st = null;
    if (rec.form === 'whole') {
      if (!rec.ranks || !rec.ranks[0]) return [];
      rk = rec.ranks[0].key;
      seg = vm.segs.get(rk);
    } else {
      var stage = rec.stages && rec.stages[0];
      if (!stage || !stage.repKey) return [];
      rk = stage.repKey;
      st = stage.pp;
      seg = vm.segs.get(rk);
    }
    if (!seg || seg.mode !== 'layered' || !seg.passes) return [];
    var mpis = modelPassIndexes(seg);
    if (!mpis.length) return [];
    var seq = phaseSeqOf(mpis.map(function (i) { return seg.passes[i]; }));
    var items = [];
    for (var k = 0; k < mpis.length; k++) {
      var p = seg.passes[mpis[k]];
      var ph = p.phase === 'decode' ? 'decode' : 'prefill';
      var n = seq[k];
      var label = ph === 'decode' ? 'Decode ' + n : 'Prefill ' + n;
      var s = { rk: rk, kind: 'pass', passIdx: mpis[k] };
      if (st != null) { s.st = st; s.chunkK = k + 1; }
      items.push({ phase: ph, n: n, label: label, sel: s, d: p.d });
    }
    return items;
  }
  function phaseNavBox() {
    var items = phaseNavItems();
    if (!items.length) return null;
    var nPre = 0, nDec = 0;
    items.forEach(function (it) {
      if (it.phase === 'decode') nDec++;
      else nPre++;
    });
    var box = h('div', 'mb-phase' + (phaseNavCollapsed ? ' is-collapsed' : ''));
    var bar = h('div', 'mb-phase-bar');
    bar.appendChild(h('span', 'mb-phase-title', 'Prefill / Decode'));
    var sum = [];
    if (nPre) sum.push('Prefill ×' + nPre);
    if (nDec) sum.push('Decode ×' + nDec);
    bar.appendChild(h('span', 'mb-phase-sum', sum.join(' · ')));
    var btn = h('button', 'mb-phase-toggle', phaseNavCollapsed ? '展开' : '收起');
    btn.type = 'button';
    btn.title = phaseNavCollapsed ? '展开 Prefill / Decode 方块' : '收起 Prefill / Decode 方块';
    btn.onclick = function (ev) {
      if (ev && ev.stopPropagation) ev.stopPropagation();
      phaseNavCollapsed = !phaseNavCollapsed;
      renderModBar();
    };
    bar.appendChild(btn);
    box.appendChild(bar);
    if (phaseNavCollapsed) return box;
    items.forEach(function (it) {
      var on = !!(sel && sameSel(sel, it.sel));
      var cls = 'mb-ph' + (it.phase === 'prefill' ? ' pre' : it.phase === 'decode' ? ' dec' : '')
        + (on ? ' on' : '');
      var tile = h('div', cls);
      tile.appendChild(h('span', 'nm', it.label));
      if (it.d != null && it.d > 0) tile.appendChild(h('span', 'du', U.fmtUs(it.d)));
      tile.title = '定位左侧结构树：' + it.label;
      tile.onclick = function () {
        var s2 = { rk: it.sel.rk, kind: 'pass', passIdx: it.sel.passIdx };
        if (it.sel.st != null) { s2.st = it.sel.st; s2.chunkK = it.sel.chunkK; }
        s2.src = 'phase';
        if (!sel || !sameSel(sel, s2)) setSel(s2);
        else {
          var row = $('tree') && $('tree').querySelector('.t-row.sel');
          if (row && row.scrollIntoView) row.scrollIntoView({ block: 'nearest' });
        }
      };
      box.appendChild(tile);
    });
    return box;
  }

  /** #4 模块分层耗时汇总（大字，置于最上方）：模块耗时按降序排布 + 比例条 */
  function renderModBar() {
    var mb = $('modbar'); clear(mb);
    var rec = vm && vm.rec;
    if (!rec || rec.layers <= 0 || rec.mode === 'degraded') {
      mb.className = 'mb-none';
      return;
    }
    var p = rec.confidence === 'weak' ? null : ensureProfile();
    mb.className = '';
    var nav = phaseNavBox();
    if (nav) mb.appendChild(nav);
    if (rec.confidence === 'weak' && !nav) {
      mb.className = 'mb-none';
      return;
    }
    var mh = h('div', 'mb-head');
    mh.appendChild(h('span', '', '模块分层耗时汇总'));
    mb.appendChild(mh);
    if (p) {
      var list = [];
      Object.keys(p.modUs).forEach(function (key) {
        var def = null;
        for (var di = 0; di < MOD_DEFS.length; di++) if (MOD_DEFS[di].key === key) { def = MOD_DEFS[di]; break; }
        if (!def) return;
        list.push({ key: key, label: modLabelOf(key, def.label), cat: def.cat, us: p.modUs[key], n: p.modN[key] });
      });
      if (p.whole) {
        if (p.pre > 0) list.push({ key: 'pre', label: '前处理', cat: 'cast', us: p.pre, n: 0 });
        if (p.gap > 0) list.push({ key: 'gap', label: '窗间/未归属', cat: 'other', us: p.gap, n: 0 });
        if (p.post > 0) list.push({ key: 'post', label: '后处理', cat: 'argmax', us: p.post, n: 0 });
      }
      list.sort(function (a, b) { return b.us - a.us; });
      var total = 0;
      list.forEach(function (m) { total += m.us; });
      var chips = h('div', 'mb-chips');
      list.forEach(function (m, i) {
        var c = h('div', 'mc' + (i === 0 ? ' hi' : ''));
        var dot = h('i', 'dot'); dot.style.background = modColor(m.key);
        c.appendChild(dot);
        var nm = m.label + (m.n ? ' ×' + m.n : '');
        c.appendChild(h('span', 'n', nm));
        var ub = h('b', 'u', U.fmtUs(m.us));
        c.appendChild(ub);
        c.appendChild(h('span', 'p', total > 0 ? (m.us / total * 100).toFixed(1) + '%' : ''));
        if (i === 0) c.appendChild(h('span', 'badge', '耗时最高'));
        c.title = nm + '：' + U.fmtUs(m.us) + (m.n ? '（' + m.n + ' 个半层窗/段）' : '');
        chips.appendChild(c);
      });
      mb.appendChild(chips);
      var tr = h('div', 'mb-track');
      list.forEach(function (m) {
        var i2 = h('i');
        if (total > 0) i2.style.width = Math.max(0.4, m.us / total * 100) + '%';
        i2.style.background = modColor(m.key);
        tr.appendChild(i2);
      });
      mb.appendChild(tr);
      if (p.specN) {
        var mtpN = rec.summary && rec.summary.mtpN;
        var specTxt = mtpN
          ? ('投机推理 MTP×' + mtpN + '（' + mtpModTxt(null, rec) + '，未计入占比）')
          : ('主 chunk 结束锚后投机推理 ×' + p.specN + '（未计入占比）');
        mb.appendChild(h('div', 'mb-loading', specTxt));
      }
      return;
    }
    mb.appendChild(h('div', 'mb-loading',
      vm._profDead ? '该数据集无分层窗结构，模块汇总不可用'
                   : '正在统计模块分层耗时（算子明细解析中）…'));
  }

  /* ---------------- 算子条带 ---------------- */
  function rowsInRange(seg, t0, t1) {
    var out = [];
    if (!seg || !seg.rows) return out;
    var map = seg.map, minStart = seg.minStart || 0;
    var nameK = map.has('name'), startK = map.has('start'), durK = map.has('dur');
    for (var i = 1; i < seg.rows.length; i++) {
      var row = seg.rows[i];
      if (!row) continue;
      var s = null;
      if (startK) {
        var v = g.PA.csv.num(map.get(row, 'start'));
        if (v !== null) s = v - minStart;
      }
      if (t1 === Infinity || t1 === -Infinity) {
        // file：全收
      } else if (s === null || s < t0 || s > t1) continue;
      var dur = durK ? g.PA.csv.num(map.get(row, 'dur')) : null;
      var nm = nameK ? map.getTrim(row, 'name') : null;
      if (nm === null || nm === undefined) continue;
      out.push({ i: i, nm: nm, s: s, dur: dur, dnull: dur === null });
    }
    return out;
  }

  function utilVals(seg, row, map) {
    var defs = SEM.utilCols.tableCols, out = {};
    for (var i = 0; i < defs.length; i++) {
      var c = defs[i];
      if (!c.kind || !map.has(c.key)) continue;
      var v = g.PA.csv.num(map.get(row, c.key));
      if (v !== null) out[c.key] = { v: v, kind: c.kind };
    }
    return out;
  }

  function renderBand() {
    var cvs = $('band'), axis = $('axis');
    var res = resolveSel(vm, sel, sel.rk ? vm.segs.get(sel.rk) : null);
    var seg = res.seg;
    if (!seg || !seg.rows) {
      // 结构已秒开、算子明细未解析完成：占位
      $('bandTitle').textContent = selLabel();
      clear($('bandStat'));
      var cW = $('bandWrap').clientWidth || 800;
      cvs.width = cW; cvs.height = 30;
      var cx2 = cvs.getContext('2d');
      cx2.clearRect(0, 0, cW, 30);
      cx2.fillStyle = themeColor('canvas-muted', 'rgba(140,160,180,.55)');
      cx2.font = '12px sans-serif';
      cx2.textAlign = 'center';
      cx2.fillText(seg ? '解析算子明细中…' : '该卡数据不可用', cW / 2, 20);
      return;
    }
    var W = Math.max(160, ($('bandWrap').clientWidth || $('band').clientWidth || 800)) - 2;
    var kerns = rowsInRange(seg, res.t0, res.t1);
    var label = selLabel();
    $('bandTitle').textContent = label;
    $('bandMeta').textContent = (sel.rk === segDirKey() ? '' : '') + '耗时 ' + U.fmtUs(
      kerns.reduce(function (a, x) { return a + (x.dur || 0); }, 0));
    // t0/t1 可视化界（含 dur 延展；t 未定义统一 = 界为内核范围）
    var t0 = res.t0 === -Infinity ? 0 : res.t0;
    var ks = kerns.filter(function (k) { return k.s !== null; })
      .sort(function (a, b) { return a.s - b.s; });
    var lastEnd = 0;
    if (!isFinite(res.t1) && ks.length) t0 = ks[0].s;
    var t1 = res.t1;
    if (ks.length) {
      if (!isFinite(t1) || res.t1 === Infinity) {
        t1 = ks[0].s;
        ks.forEach(function (k) { t1 = Math.max(t1, k.s + (k.dur || 0)); });
      } else {
        ks.forEach(function (k) { lastEnd = Math.max(lastEnd, k.s + (k.dur || 0)); });
      }
    } else if (res.t1 === Infinity || res.t1 === -Infinity) { t1 = t0 + 1; }
    if (!(t1 > t0)) t1 = t0 + 1;
    var span = t1 - t0;
    var dpr = (window.devicePixelRatio || 1);
    var aggregated = ks.length > BAND_CAP;
    if (aggregated) $('bandMeta').textContent += ' · 条带按像素合并';
    var laneEnd = [];
    if (!aggregated) {
      kerns.forEach(function (k) {
        if (k.s === null) { k._lane = -1; return; }
        var end = k.s + (k.dur || 0);
        var l = 0;
        for (; l < laneEnd.length; l++) if (k.s >= laneEnd[l]) break;
        laneEnd[l] = Math.max(end, laneEnd[l] || 0);
        k._lane = l;
      });
    }
    var lanes = aggregated ? 1 : laneEnd.length;
    var Hpx = Math.max(24, lanes * rowH + 6);
    cvs.width = W * dpr; cvs.height = Hpx * dpr;
    cvs.style.height = Hpx + 'px';
    var cx = cvs.getContext('2d');
    cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cx.clearRect(0, 0, W, Hpx);
    var x0 = function (s) { return ((s - t0) / span) * W; };
    kernRects = [];
    if (aggregated) {
      var bins = Math.max(1, Math.floor(W));
      var buckets = new Array(bins);
      for (var bi = 0; bi < ks.length; bi++) {
        var bk = ks[bi];
        var bx = Math.floor(((bk.s - t0) / span) * bins);
        if (bx < 0) bx = 0;
        if (bx >= bins) bx = bins - 1;
        var bucket = buckets[bx];
        if (!bucket) {
          bucket = buckets[bx] = { n: 0, dur: 0, s0: bk.s, s1: bk.s + (bk.dur || 0), cats: {} };
        }
        bucket.n++;
        bucket.dur += bk.dur || 0;
        if (bk.s < bucket.s0) bucket.s0 = bk.s;
        var be = bk.s + (bk.dur || 0);
        if (be > bucket.s1) bucket.s1 = be;
        var bcat = catOf(bk.nm);
        bucket.cats[bcat] = (bucket.cats[bcat] || 0) + 1;
      }
      for (var px = 0; px < bins; px++) {
        var slot = buckets[px];
        if (!slot) continue;
        var topCat = 'other', topN = 0;
        for (var ck in slot.cats) {
          if (slot.cats[ck] > topN) { topN = slot.cats[ck]; topCat = ck; }
        }
        var xxb = px * (W / bins);
        var wwb = Math.max(1, W / bins);
        cx.fillStyle = catColor(topCat);
        cx.fillRect(xxb, 1, wwb, rowH - 2);
        kernRects.push({
          x0: xxb, x1: xxb + wwb, y: 1, h: rowH - 2,
          k: { nm: '合并 ' + slot.n + ' 个算子', s: slot.s0, dur: slot.dur, dnull: false, agg: true }
        });
      }
    } else {
    var utilKeys = [];
    SEM.utilCols.tableCols.forEach(function (c) { if (c.kind && seg.map.has(c.key)) utilKeys.push(c.key); });
    var ratioKeys = utilKeys.filter(function (k) { return SEM.utilCols.kindOf(k) === 'ratio'; });
    var utilYs = Hpx - utilH - 2;
    kerns.forEach(function (k) {
      var c1 = catColor(catOf(k.nm));
      if (k.s === null) { // 无时间行：文件尾部按序排列在最底独立 lane
        cx.fillStyle = c1; cx.globalAlpha = .35;
        cx.fillRect(1, Hpx - utilH - rowH - 1, 2, rowH);
        cx.globalAlpha = 1;
        kernRects.push({ x0: 0, x1: 2, y: Hpx - utilH - rowH - 1, h: rowH, k: k, fake: true });
        return;
      }
      var xx = x0(k.s), ww = Math.max(1, (k.dur || 0) / span * W);
      var yy = k._lane * rowH + 1;
      cx.fillStyle = c1;
      cx.fillRect(xx, yy, Math.max(1.4, ww), rowH - 2);
      // 利用率色带（比值域 0-1；取主导 ratio）
      if (ratioKeys.length) {
        var best = null;
        for (var ui = 0; ui < ratioKeys.length; ui++) {
          var vv = g.PA.csv.num(seg.map.get(seg.rows[k.i], ratioKeys[ui]));
          if (vv !== null && (best === null || vv > best.v)) best = { v: vv, key: ratioKeys[ui] };
        }
        if (best) {
          // ratio 值域 0-1 或 0-100（实测两种都有）；>1 按百分比折算
          var uv = best.v > 1 ? best.v / 100 : best.v;
          uv = Math.min(1, Math.max(0, uv));
          cx.globalAlpha = .28 + .72 * uv;
          cx.fillStyle = themeColor('util-bar', '#37e0c3');
          cx.fillRect(xx, utilYs, Math.max(1.4, ww), utilH);
          cx.globalAlpha = 1;
          k._ur = best;
        }
      }
      kernRects.push({ x0: xx, x1: xx + ww, y: yy, h: rowH - 2, k: k });
    });
    }
    // MTP 投机步区间：整文件/跨步视图下铺一层标记，避免 FA 色块被当成主模型层
    // （同 specStep 的连续窗段画一条带；hc 步号按主 chunk 重置，多次 decode 各画各的）
    if (seg.windows && sel && sel.kind !== 'span') {
      var mtpCol = catColor('argmax');
      for (var wi = 0; wi < seg.windows.length; wi++) {
        var sw = seg.windows[wi];
        if (!sw.spec || !sw.specStep) continue;
        if (wi > 0) {
          var pv = seg.windows[wi - 1];
          if (pv.spec && pv.specStep === sw.specStep) continue; // 段内非首窗
        }
        var ms = sw.specPreS != null ? sw.specPreS : sw.s;
        var me = sw.e;
        for (var wj = wi; wj < seg.windows.length; wj++) {
          var sw2 = seg.windows[wj];
          if (!sw2.spec || sw2.specStep !== sw.specStep) break;
          me = Math.max(me, sw2.e);
          if (sw2.specPostE != null) me = Math.max(me, sw2.specPostE);
        }
        if (me <= t0 || ms >= t1) continue;
        var ox = x0(Math.max(ms, t0));
        var o1 = x0(Math.min(me, t1));
        var ow = Math.max(2, o1 - ox);
        cx.globalAlpha = 0.12;
        cx.fillStyle = mtpCol;
        cx.fillRect(ox, 0, ow, Hpx);
        cx.globalAlpha = 1;
        cx.strokeStyle = mtpCol;
        cx.lineWidth = 1;
        cx.strokeRect(ox + 0.5, 0.5, ow - 1, Math.max(2, Hpx - 1));
        if (ow >= 36) {
          cx.fillStyle = mtpCol;
          cx.font = '10px sans-serif';
          cx.textAlign = 'left';
          cx.fillText('MTP ' + sw.specStep, ox + 3, 11);
        }
      }
    }
    // 空态
    if (!kerns.length) {
      cx.fillStyle = themeColor('canvas-muted', 'rgba(140,160,180,.5)');
      cx.font = '12px sans-serif';
      cx.textAlign = 'center';
      cx.fillText('该范围内无算子行', W / 2, Hpx / 2);
    }
    // 时间轴
    axis.width = W * dpr; axis.height = 18 * dpr;
    axis.style.height = '18px';
    var ax = axis.getContext('2d');
    ax.setTransform(dpr, 0, 0, dpr, 0, 0);
    ax.clearRect(0, 0, W, 18);
    ax.strokeStyle = themeColor('canvas-axis', '#2d4054'); ax.fillStyle = themeColor('canvas-axis-text', '#9fb2c3');
    ax.font = '10px Cascadia Mono, Consolas, monospace';
    var nTick = Math.max(2, Math.floor(W / 130));
    for (var ti = 0; ti <= nTick; ti++) {
      var f = ti / nTick;
      var xv = f * W;
      var tv = t0 + f * span;
      ax.beginPath(); ax.moveTo(xv, 0); ax.lineTo(xv, 5); ax.stroke();
      ax.fillText(U.fmtUs(tv), xv + 3, 13);
    }
    // 命中统计
    var stat = $('bandStat'); clear(stat);
    stat.appendChild(h('span', '', '算子 ' + h2b(kerns.length) + ' 个'));
    stat.appendChild(h('span', '', '总耗时 ' + U.fmtUs(kerns.reduce(function (a, k) { return a + (k.dur || 0); }, 0))));
    stat.appendChild(h('span', '', '时间轴 ' + U.fmtUs(t0) + ' → ' + U.fmtUs(t1)));
    var byC = {};
    kerns.forEach(function (k) { var c = catOf(k.nm); byC[c] = (byC[c] || 0) + 1; });
    ['SWA', 'C4A', 'C128A', 'Dense', 'DSA', 'SFA', 'LA', 'FA', 'SA', 'MoE', 'comm', 'cast', 'argmax', 'marker', 'other'].forEach(function (c) {
      if (byC[c]) {
        var sp = h('span', '');
        var i = h('i'); i.style.background = catColor(c);
        i.style.display = 'inline-block'; i.style.width = '7px'; i.style.height = '7px';
        i.style.borderRadius = '2px'; i.style.marginRight = '3px';
        sp.appendChild(i);
        sp.appendChild(document.createTextNode(c + ' ' + byC[c]));
        stat.appendChild(sp);
      }
    });
    // tooltip 命中缓存绑定
    kernRects = kernRects.filter(function (r) { return r.k.s !== null; });
  }
  function h2b(n) { return n; }
  function segDirKey() { return sel.rk; }

  function selLabel() {
    var rec = vm.rec;
    if (!sel) return '—';
    var base = sel.rk && sel.rk !== rec.ranks[0].key && rec.form === 'run'
      ? '[' + cardNameOf(rankDirOf(rec, sel.rk)) + '] ' : '';
    if (sel.kind === 'file') return base + '整份文件';
    if (sel.kind === 'pre') return base + '前处理段';
    if (sel.kind === 'post') return base + '后处理段（至投机锚）';
    if (sel.kind === 'span') {
      var part = sel.spec === 'pre' ? '前处理' : sel.spec === 'post' ? '后处理' : '区间';
      return base + (sel.specStep ? ('投机步 ' + sel.specStep + ' · ') : '') + part;
    }
    var pi = sel.passIdx != null ? sel.passIdx : 0;
    var label;
    if (rec.form === 'whole') {
      var rps = rec.passes || [];
      var rp = rps[pi];
      var isSampling = rp && rp.sampling;
      if (rp && (rp.mtp || sel.spec === 'mtp' || sel.specStep)) {
        label = base + '投机步 ' + (sel.specStep || rp.specStep || '');
      } else {
        // 「chunk N」（主 chunk 另见结构树「主模型」标注）；附相位标签（Prefill/Decode）
        label = base + 'chunk ' + (pi + 1) + (isSampling ? ' · 采样' : '');
        if (rp && rp.phase) {
          var phW = phaseTagOf(rp.phase, phaseSeqOf(rps)[pi]);
          if (phW) label += ' · ' + phW;
        }
      }
    } else {
      // run：chunk 节点相位化标签（Prefill 1 / Decode 2…，无相位回退 chunk N）；
      // 单 stage（无 PP 切分）不冠 pp 前缀
      var sg2 = sel.rk ? vm.segs.get(sel.rk) : null;
      var p2 = sg2 && sg2.passes ? sg2.passes[pi] : null;
      var chLabel = 'chunk ' + (sel.chunkK || (pi + 1));
      if (p2 && p2.phase) {
        var mpis = modelPassIndexes(sg2);
        var kk = mpis.indexOf(pi);
        if (kk >= 0) {
          var phT = phaseTagOf(p2.phase, phaseSeqOf(mpis.map(function (m2) {
            return sg2.passes[m2];
          }))[kk]);
          if (phT) chLabel = phT;
        }
      }
      label = base + ((rec.stages || []).length > 1 && sel.st != null ? 'pp' + sel.st + ' · ' : '') + chLabel;
    }
    if (sel.kind === 'pass') return label;
    if (sel.kind === 'layer') {
      if (sel.spec === 'fa') return label + ' · FA 全注意';
      if (sel.spec === 'moe') return label + ' · MoE';
      if (sel.spec === 'post') return label + ' · 后处理';
      var j = sel.layerJ != null ? sel.layerJ : ((sel.w0 != null && sel.w1 != null) ? '对' : sel.w0 + 1);
      var ltxt = label + ' · 层 ' + j;
      if (sel.phase) { // 阶段子行：附层型专属注意阶段名（如 LinearAttention）/ FFN·MoE 阶段
        var sgs = sel.rk ? vm.segs.get(sel.rk) : null;
        var ww = sgs && sgs.windows ? sgs.windows[sel.w0] : null;
        ltxt += ' · ' + (ww ? (nameOfPhase(rec.model, sel.layerJ, ww) || '子窗') : '子窗');
      }
      return ltxt;
    }
    return label;
  }

  /* ---------------- 命中交互（tip / 详情抽屉） ---------------- */
  function attachBandEvents() {
    var wrap = $('bandWrap'), cvs = $('band'), tip = $('tip');
    cvs.addEventListener('mousemove', function (ev) {
      var rect = cvs.getBoundingClientRect();
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      var hit = null;
      for (var i = 0; i < kernRects.length; i++) {
        var r = kernRects[i];
        if (mx >= r.x0 && mx <= r.x1 && my >= r.y && my <= r.y + r.h) { hit = r; break; }
      }
      if (!hit) { tip.style.display = 'none'; cvs.style.cursor = 'default'; return; }
      cvs.style.cursor = 'pointer';
      var k = hit.k, seg = sel.rk ? vm.segs.get(sel.rk) : null;
      var htm = '<div class="tip-n">' + esc(k.nm) + '</div>';
      htm += '<div class="tip-r">' + (k.s !== null ? '起 ' + U.fmtUs(k.s) : '起 —') +
             ' · 长 ' + (k.dnull ? '—(N/A)' : U.fmtUs(k.dur)) + '</div>';
      if (k._ur) htm += '<div class="tip-r">' + esc(k._ur.key) + ' = ' + U.fmtRatio(k._ur.v) + '</div>';
      tip.innerHTML = htm;
      tip.style.display = 'block';
      var tx = ev.clientX - rect.left + 14, ty = ev.clientY - rect.top - 6;
      if (tx + 240 > rect.width) tx = ev.clientX - rect.left - 250;
      tip.style.left = tx + 'px'; tip.style.top = ty + 'px';
      wrap._cur = k;
    });
    cvs.addEventListener('mouseleave', function () { tip.style.display = 'none'; wrap._cur = null; });
    cvs.addEventListener('click', function () {
      if (!wrap._cur || wrap._cur.agg) return;
      showDrawer(wrap._cur);
    });
  }

  function showDrawer(k) {
    var seg = sel.rk ? vm.segs.get(sel.rk) : null;
    if (!seg) return;
    $('drwTitle').textContent = k.nm;
    var body = $('drwBody'); clear(body);
    var map = seg.map;
    var row = (k.i != null) ? seg.rows[k.i] : null;
    var headers = seg.rows[0];
    var added = false;
    function addRow(kk, vv, mono) {
      var d = h('div', 'drow');
      d.appendChild(h('div', 'k', kk));
      var v = h('div', mono ? 'v' : '', String(vv == null ? '' : vv));
      d.appendChild(v);
      body.appendChild(d);
      added = true;
    }
    // 派生语义字段
    var s0 = k.s !== null ? k.s : null;
    if (s0 !== null) addRow('归零后 Start(us)', U.fmtNum(s0, 4), true);
    if (k.dur != null) addRow('归零后 Duration(us)', U.fmtNum(k.dur, 4), true);
    else if (!k.dnull) { }
    var nms = k.nm;
    addRow('类别', catOf(nms) + (catOf(nms) === 'other' ? '（未识别）' : ''), false);
    addRow('所属 rank', sel.rk, true);
    if (!row) {
      if (!added) body.appendChild(h('div', 'loading-hint', '无明细'));
      $('drawer').classList.add('open');
      return;
    }
    // util 键
    var u = utilVals(seg, row, map);
    Object.keys(u).forEach(function (key) {
      var c = u[key];
      addRow(key, c.kind === 'ratio' ? U.fmtRatio(c.v) : U.fmtUs(c.v), true);
    });
    // 原始列
    var mapRaw = map._idx || null;
    for (var ci = 0; ci < headers.length; ci++) {
      if (!headers[ci]) continue;
      var val = row[ci] == null ? '' : String(row[ci]).replace(/\s+$/, '');
      if (val !== '') addRow(String(headers[ci]).trim(), val, true);
    }
    if (!added) body.appendChild(h('div', 'loading-hint', '无明细'));
    $('drawer').classList.add('open');
  }
  $('drwClose').onclick = function () { $('drawer').classList.remove('open'); };
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { $('drawer').classList.remove('open'); hideDlg(); }
  });

  /* ---------------- 统计表 ---------------- */
  var tblSort = { key: null, dir: 0 };   // 表排序：key（lead 或 util key）、dir 1=升 -1=降、0=取消
  var tblFilt = '';                      // 表筛选：Name / Input Shapes 子串（不区分大小写）
  function tableAgg(seg, rng) {
    var rows = seg.rows, map = seg.map;
    var ft = tblFilt ? String(tblFilt).trim().toLowerCase() : '';
    var sub;
    if ((!isFinite(rng.t0) && !isFinite(rng.t1) || (rng.t0 === -Infinity && rng.t1 === Infinity)) && !ft) {
      sub = null; // 整文件且无筛选：直接用原 rows + all scope
    } else {
      var canF = ft && map.has('name');
      sub = [rows[0]];
      for (var i = 1; i < rows.length; i++) {
        var row = rows[i];
        if (canF) {
          var nm = String(map.get(row, 'name') || '').toLowerCase();
          var ok = nm.indexOf(ft) >= 0;
          if (!ok && map.has('shapes')) {
            var shp = String(map.get(row, 'shapes') || '').toLowerCase();
            ok = shp.indexOf(ft) >= 0;
          }
          if (!ok) continue;
        }
        var s0 = null;
        if (map.has('start')) {
          var v = g.PA.csv.num(map.get(row, 'start'));
          if (v !== null) s0 = v - (seg.minStart || 0);
        }
        if (s0 !== null && s0 >= rng.t0 && s0 <= rng.t1) sub.push(row);
      }
    }
    var agg = g.PA.stats.aggregate({
      rows: sub || rows, map: map, minStart: sub ? 0 : (seg.minStart || 0),
      scope: sub ? g.PA.stats.scopeAll() : g.PA.stats.scopeAll(), sem: SEM
    });
    return agg;
  }
  /** 排序状态循环：未排 → 升序 → 降序 → 取消 */
  function cycleSort(key) {
    if (!tblSort || tblSort.key !== key) tblSort = { key: key, dir: 1 };
    else if (tblSort.dir === 1) tblSort = { key: key, dir: -1 };
    else tblSort = { key: null, dir: 0 };
    renderTable();
  }
  function tblCell(grp, ckey) {
    switch (ckey) {
      case 'name':    return { v: grp.name, s: true };
      case 'shapes':  return { v: grp.shapes || '', s: true };
      case 'count':   return { v: grp.count, s: false };
      case 'durTotal': return { v: grp.durTotal, s: false };
      case 'durAvg':  return { v: grp.avg ? grp.avg.v : null, s: false };
    }
    var cell = grp.util[ckey];
    return { v: cell ? cell.v : null, s: false };
  }
  function sortGroups(gs) {
    if (!tblSort || !tblSort.key) return gs;
    var k = tblSort.key, dir = tblSort.dir;
    return gs.slice().sort(function (a, b) {
      var av = tblCell(a, k).v, bv = tblCell(b, k).v;
      var aN = av == null, bN = bv == null;
      if (aN && bN) return 0;
      if (aN) return 1;
      if (bN) return -1;
      var r;
      if (typeof av === 'number' && typeof bv === 'number') r = av - bv;
      else { av = String(av); bv = String(bv); r = av < bv ? -1 : av > bv ? 1 : 0; }
      return r * dir;
    });
  }
  function scopeFor(which) {
    // A 当前范围 / B 所在 chunk/全段 / C 整份文件
    var res = resolveSel(vm, sel, vm.segs.get(sel.rk));
    if (which === 'C') return { t0: -Infinity, t1: Infinity, label: '整份文件' };
    var seg = res.seg;
    if (which === 'A') return { t0: res.t0, t1: res.t1, label: selLabel() };
    // B
    if (vm.rec.form === 'whole') {
      var segB = vm.segs.get(vm.rec.ranks[0].key);
      var pi = sel.passIdx != null ? sel.passIdx : (vm.rec.primaryIdx || 0);
      var p = segB && segB.passes[pi];
      if (sel.kind === 'file') return { t0: -Infinity, t1: Infinity, label: '整份文件' };
      if (p) return { t0: p.s, t1: p.e, label: (sel.kind === 'pre' || sel.kind === 'post') ? '主模型 chunk 全段' : ('chunk ' + (pi + 1) + ' 全段') };
      return { t0: -Infinity, t1: Infinity, label: '整份文件' };
    }
    // run：B = 该卡全部 chunk 段
    if (seg) {
      var ps = seg.passes;
      if (ps && ps.length) {
        var lo = Math.min.apply(null, ps.map(function (x) { return x.s; }));
        var hi = Math.max.apply(null, ps.map(function (x) { return x.e; }));
        return { t0: lo, t1: hi, label: '该卡全部 chunk' };
      }
    }
    return { t0: -Infinity, t1: Infinity, label: '整份文件' };
  }
  var LAST_AG = null, LAST_AG_SCOPE = null;

  function renderTable() {
    LAST_AG = null;
    var seg = sel.rk ? vm.segs.get(sel.rk) : null;
    var wrap = $('tabWrap'); clear(wrap);
    var segEl = $('scopeSeg'); clear(segEl);
    if (!seg) {
      wrap.appendChild(h('div', 'loading-hint', '算子数据解析中，请稍候…'));
      return;
    }
    // 作用域按钮
    var A = scopeFor('A'), B = scopeFor('B'), C = scopeFor('C');
    var btnDefs = [
      { key: 'A', label: truncate(A.label, 26) },
      { key: 'B', label: truncate(B.label, 26) },
      { key: 'C', label: '整份文件' }
    ];
    var sameAB = A.t0 === B.t0 && A.t1 === B.t1;
    btnDefs.forEach(function (bd) {
      var b = h('button', scopeChoice === bd.key ? 'on' : '', bd.label);
      if (sameAB && bd.key === 'B') { b.disabled = true; b.title = '与当前范围相同'; }
      b.onclick = function () { scopeChoice = bd.key; renderTable(); };
      segEl.appendChild(b);
    });
    var rng = scopeChoice === 'A' ? A : (scopeChoice === 'B' ? B : C);
    if (scopeChoice === 'A' && !isFinite(A.t0) && A.t0 !== -Infinity) rng = A;
    var t0c = Date.now();
    var ag;
    try { ag = tableAgg(seg, rng); }
    catch (e) {
      var eb = h('div', 'errbox');
      eb.textContent = '统计失败：' + (e && e.message || e);
      wrap.appendChild(eb);
      return;
    }
    // 排序（含筛选结果；空 key 保持原始顺序）
    ag.groups = sortGroups(ag.groups);
    if (ag.groups.length > 400) ag.groups = ag.groups.slice(0, 400);
    var tb = h('table', 'stattbl');
    var thead = h('thead');
    var headRow = h('tr');
    var lead = ['Name', 'Input Shapes', 'Count', 'Duration(us)(总)', 'Duration(us)(平均)'];
    var leadKeys = ['name', 'shapes', 'count', 'durTotal', 'durAvg'];
    var metas = [];
    lead.forEach(function (l, i) {
      metas.push({ key: leadKeys[i], label: l, cls: (i === 0 || i === 1) ? 'l' : '' });
    });
    var cols = [];
    ag.cols.forEach(function (c) {
      if (!c.kind || ag.present.indexOf(c.key) < 0) return;
      cols.push(c);
      metas.push({ key: c.key, label: c.label, cls: '' });
    });
    metas.forEach(function (m) {
      var th = h('th', m.cls + ' sortable');
      if (isRatioKey(m.key)) {
        th.style.background = 'hsla(' + ratioHue(m.key) + ',85%,60%,.15)';
        th.style.borderBottomColor = 'hsla(' + ratioHue(m.key) + ',85%,65%,.5)';
      }
      var tl = document.createElement('span');
      tl.textContent = m.label;
      th.appendChild(tl);
      if (tblSort && tblSort.key === m.key) {
        var ar = h('span', 'arr', tblSort.dir > 0 ? '▲' : '▼');
        th.appendChild(ar);
      }
      th.title = '点击排序（升序 → 降序 → 取消）';
      th.onclick = function () { cycleSort(m.key); };
      headRow.appendChild(th);
    });
    thead.appendChild(headRow); tb.appendChild(thead);
    var tbody = h('tbody');
    ag.groups.forEach(function (grp) {
      var tr = h('tr');
      var tdN = h('td', 'l gn', grp.name); tdN.title = grp.name;
      tr.appendChild(tdN);
      var tdS = h('td', 'l sh', grp.shapes || ''); tdS.title = grp.shapes || '';
      tr.appendChild(tdS);
      tr.appendChild(h('td', '', String(grp.count)));
      var d1 = h('td', '', U.fmtNum(grp.durTotal));
      if (grp.missDur) {
        var sup = h('sup', '', grp.missDur + ' 缺');
        d1.appendChild(sup);
      }
      tr.appendChild(d1);
      tr.appendChild(h('td', '', grp.avg.v === null ? '<span class=em>—</span>' : U.fmtNum(grp.avg.v)));
      // 行内 ratio 最高 → 该格实底加亮（一眼看出本条算子瓶颈引擎）
      var maxV = null, maxKey = null;
      cols.forEach(function (c) {
        if (c.kind !== 'ratio') return;
        var cv = grp.util[c.key];
        if (cv && cv.v !== null && (maxV === null || cv.v > maxV)) { maxV = cv.v; maxKey = c.key; }
      });
      cols.forEach(function (c) {
        var cell = grp.util[c.key] || { v: null };
        var tv;
        if (cell.v === null) { tv = '<span class="em">—</span>'; }
        else if (c.kind === 'ratio') tv = U.fmtRatio(cell.v);
        else tv = U.fmtNum(cell.v, 3);
        var td = h('td', '', ''); td.innerHTML = tv;
        if (cell.v !== null && c.kind === 'ratio') {
          var isTop = c.key === maxKey;
          paintRatio(td, c.key, cell.v, isTop);
          if (isTop) td.title = '本行占比最高：' + tv;
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    tb.appendChild(tbody);
    // 合计行
    var tf = h('tfoot');
    var trT = h('tr');
    trT.appendChild(h('td', '', '合计 (' + ag.nRows + ' 行)'));
    trT.appendChild(h('td', '', ''));
    trT.appendChild(h('td', '', String(ag.totals.count)));
    trT.appendChild(h('td', '', U.fmtNum(ag.totals.durTotal) + (ag.totals.missDur ? '（' + ag.totals.missDur + ' 行缺）' : '')));
    trT.appendChild(h('td', '', ag.totals.avg.v === null ? '—' : U.fmtNum(ag.totals.avg.v)));
    var tMaxV = null, tMaxKey = null;
    cols.forEach(function (c) {
      if (c.kind !== 'ratio') return;
      var cv = ag.totals.util[c.key];
      if (cv && cv.v !== null && (tMaxV === null || cv.v > tMaxV)) { tMaxV = cv.v; tMaxKey = c.key; }
    });
    cols.forEach(function (c) {
      var cell = ag.totals.util[c.key] || { v: null };
      var tv = cell.v === null ? '—' : (c.kind === 'ratio' ? U.fmtRatio(cell.v) : U.fmtNum(cell.v, 3));
      var td = h('td', '', tv);
      if (cell.v !== null && c.kind === 'ratio') {
        var isTop = c.key === tMaxKey;
        paintRatio(td, c.key, cell.v, isTop);
        if (isTop) td.title = '合计行占比最高：' + tv;
      }
      trT.appendChild(td);
    });
    tf.appendChild(trT); tb.appendChild(tf);
    if (!ag.groups.length) {
      wrap.appendChild(h('div', 'loading-hint',
        tblFilt ? '无匹配算子（筛选：' + truncate(tblFilt, 40) + '）' : '当前范围无算子行'));
      return;
    }
    if (SEM.utilCols && ag.present.length === 0) {
      // 列模板与模型无关、按 CSV 实际列自动呈现；数据未采集利用率列（aic/aiv 全缺，
      // 任意模型同规则）→ 高亮警示条（不静默缺列），引导开启 PipeUtilization 重新采集
      wrap.appendChild(h('div', 'tbl-noutil',
        '⚠ 当前Profiling数据中未包含vec_time、vec_ratio等参数，请显示开启PipeUtilization。'));
    }
    wrap.appendChild(tb);
    LAST_AG = { ag: ag, cols: cols, lead: lead, rng: rng, label: rng.label };
    var ms = Date.now() - t0c;
    if (ms > 400) toast('统计计算耗时 ' + ms + 'ms（行数较多）', 'warn');
  }
  function truncate(s, n) { s = s || ''; return s.length > n ? s.slice(0, n - 1) + '…' : s; }

  /* ---------------- 导出 ---------------- */
  function exportText(sep, csvMode) {
    if (!LAST_AG) return null;
    var d = LAST_AG;
    var head = d.lead.concat(d.cols.map(function (c) { return c.label; }));
    var lines = [head.join(sep)];
    d.ag.groups.forEach(function (grp) {
      var cells = [grp.name, grp.shapes, grp.count, grp.durTotal, grp.avg.v === null ? '' : grp.avg.v];
      d.cols.forEach(function (c) {
        var cell = grp.util[c.key] || {};
        cells.push(cell.v === null ? '' : cell.v);
      });
      lines.push(cells.join(sep));
    });
    var t = lines.join('\n');
    if (csvMode) return '\ufeff' + t;
    return t;
  }
  function exportBtn(kind) {
    if (kind === 'csv') {
      var csvTxt = exportText(',', true);
      if (!csvTxt) { toast('没有可导出的统计', 'warn'); return; }
      dl('pa-stats.csv', csvTxt, 'text/csv');
      toast('已下载 CSV', 'ok');
    } else if (kind === 'json') {
      var d = LAST_AG;
      if (!d) { toast('没有可导出的统计', 'warn'); return; }
      dl('pa-stats.json', JSON.stringify({ label: d.label, scope: d.rng, cols: d.cols.map(function (c) { return c.label; }), groups: d.ag.groups }, null, 1), 'application/json');
      toast('已下载 JSON', 'ok');
    } else {
      var tsv = exportText('\t', false);
      if (!tsv) { toast('没有可导出的统计', 'warn'); return; }
      copyText(tsv);
    }
  }
  function dl(name, text, type) {
    var a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: type || 'text/plain' }));
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 800);
  }
  function copyText(t) {
    function legacy() {
      var ta = document.createElement('textarea');
      ta.value = t;
      ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); toast('已复制 TSV', 'ok'); }
      catch (e) { toast('复制失败：' + (e && e.message || e), 'err'); }
      ta.remove();
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(t).then(function () { toast('已复制 TSV', 'ok'); },
        legacy);
    } else legacy();
  }

  /* ---------------- 画廊 / 数据集视图 ---------------- */
  function renderGallery(list, curId) {
    var cards = $('cards'); clear(cards);
    var chips = $('dsChips'); clear(chips);
    (list || []).forEach(function (m) {
      var c = h('div', 'card');
      c.appendChild(h('div', 't', m.name || m.id));
      var mt = h('div', 'meta');
      function mr(k, v) { mt.appendChild(h('b', '', k)); mt.appendChild(h('span', '', v)); }
      mr('形态', m.form === 'run' ? 'PP run' : 'whole');
      mr('模型', m.modelId || ('未知（' + (m.layers || 0) + ' 层）'));
      mr('置信', m.confidence || '');
      var dt = new Date(m.createdAt || 0);
      mr('导入', dt.getFullYear() + '-' + String(dt.getMonth() + 1).padStart(2, '0') + '-' + String(dt.getDate()).padStart(2, '0'));
      c.appendChild(mt);
      var acts = h('div', 'row-act');
      var bOpen = h('button', 'primary', '打开');
      bOpen.onclick = function (ev) { ev.stopPropagation(); app.open(m.id); };
      var bDel = h('button', '', '删除');
      bDel.onclick = function (ev) {
        ev.stopPropagation();
        app.del(m.id, m.name || m.id); // delById 内部带确认框
      };
      acts.appendChild(bOpen); acts.appendChild(bDel);
      c.appendChild(acts);
      if (curId === m.id) c.style.borderColor = 'var(--acc)';
      cards.appendChild(c);
      // chips
      var chip = h('div', 'chip' + (curId === m.id ? ' on' : ''), m.name || m.id);
      chip.onclick = function () { app.open(m.id); };
      chips.appendChild(chip);
    });
    var hero = $('heroEmpty');
    hero.style.display = (list || []).length ? 'none' : '';
    var btnDel = $('btnDel');
    btnDel.disabled = !curId;
  }
  function setStatus(text, kind) {
    var sb = $('statusbar');
    if (!text) { sb.classList.remove('show', 'bad'); sb.textContent = ''; return; }
    sb.textContent = text;
    sb.classList.toggle('bad', kind === 'bad');
    sb.classList.add('show');
  }

  /* ---------------- 图例（按当前模型裁剪） ----------------
   * 模型层型条目仅显示命中模型实际具备的层型（如 Qwen3.5-35B = LA/FA，
   * 无 SWA/C4A/C128A/Dense/DSA）；后接通用条目（FFN/MoE 阶段、通信、Cast、
   * ArgMax、其他；Hc 标记仅当数据采用 Hc 方案时出现）。
   * 未命中模型（unknown）不显示任何层型条目 —— 与 catOf 的 CUR_MODEL 门控
   * 一致：此时条带不会出现模型专属配色，图例也不该出现。 */
  var LEGEND_TYPES = [
    { ty: 'SWA', label: 'SWA 注意层', css: 'c-swa' },
    { ty: 'C4A', label: 'C4A 注意层', css: 'c-c4a' },
    { ty: 'C128A', label: 'C128A 注意层', css: 'c-c128' },
    { ty: 'Dense', label: 'Dense 稠密层', css: 'c-dense' },
    { ty: 'DSA', label: 'DSA 注意层', css: 'c-dsa' },
    { ty: 'SFA', label: 'SFA 注意层', css: 'c-sfa' },
    { ty: 'LA', label: 'LA 线性注意层', css: 'c-la' },
    { ty: 'FA', label: 'FA 全注意层', css: 'c-fa' },
    { ty: 'SA', label: 'SA 稀疏注意层', css: 'c-sa' }
  ];
  function legendItem(label, css) {
    var s = h('span', 'lg');
    var i = h('i');
    i.style.background = 'var(--' + css + ')';
    s.appendChild(i);
    s.appendChild(document.createTextNode(label));
    return s;
  }
  /** 任一 seg 采用 Hc 方案（存在 HcPre/HcPost 层标记）才显示「Hc 标记」条目 */
  function anySchemeHc() {
    if (!vm || !vm.segs) return false;
    var it = vm.segs.values();
    var e;
    while ((e = it.next()) && !e.done) {
      if (e.value && e.value.scheme === 'hc') return true;
    }
    return false;
  }
  function renderLegend() {
    var el = $('legend');
    if (!el) return;
    clear(el);
    if (CUR_MODEL && CUR_MODEL._expanded) {
      var has = Object.create(null);
      for (var j = 1; j <= CUR_MODEL._expanded.layers; j++) {
        var ty = CUR_MODEL._expanded[j] && CUR_MODEL._expanded[j].type;
        if (ty) has[ty] = true;
      }
      LEGEND_TYPES.forEach(function (t) {
        if (has[t.ty]) el.appendChild(legendItem(t.label, t.css));
      });
    }
    el.appendChild(legendItem(moeLabel(), 'c-moe'));
    el.appendChild(legendItem('通信', 'c-comm'));
    el.appendChild(legendItem('Cast 前处理', 'c-cast'));
    el.appendChild(legendItem('ArgMax 投机', 'c-arg'));
    if (vm && vm.rec && vm.rec.summary && vm.rec.summary.mtpN) {
      el.appendChild(legendItem('MTP 投机（' + mtpModTxt(null, vm.rec) + '）', 'c-arg'));
    }
    if (anySchemeHc()) el.appendChild(legendItem('Hc 标记', 'c-mark'));
    el.appendChild(legendItem('其他', 'c-other'));
  }

  /* ---------------- 选择刷新 ---------------- */
  function setSel(s) {
    sel = s;
    scopeChoice = 'A';
    // 点选的 rank 算子明细未就绪（仅精简 seg）→ 请求后台按需解析
    //（main.js 注入 app.ensure；解析完成 refreshVm 自动补渲染，期间条带显示占位）
    if (vm && sel && sel.rk && app && app.ensure) {
      var sg = vm.segs.get(sel.rk);
      if (!sg || !sg.rows) app.ensure(sel.rk);
    }
    renderTree();
    renderSummary();
    renderModBar();
    renderBand();
    renderTable();
  }
  function sameSelDeep(a, b) { return a === b || (a && b && JSON.stringify(a) === JSON.stringify(b)); }
  function currentSel() { return sel; }

  /** 记录内持久化的模型快照来自导入时刻；模型库更新后旧数据集结构过时
   *  （如引入 C128A 前为 SWA×2+C4A×41），按 id 重链当前库实例再渲染。 */
  function liveModelOf(m) {
    if (!m || !m.id) return m;
    for (var i = 0; i < MODELS.length; i++) if (MODELS[i] && MODELS[i].id === m.id) return MODELS[i];
    return m;
  }
  /** 数据集挂载：重建全部面板。由 main.js 在 segs 有更新时调用。 */
  function mount(vmIn, opts) {
    vm = vmIn;
    // 旧缓存数据集的 rec.model = 导入时刻序列化快照（store 结构化克隆）
    if (vm && vm.rec && vm.rec.model) vm.rec.model = liveModelOf(vm.rec.model);
    CUR_MODEL = (vm && vm.rec && vm.rec.model) || null; // catOf 模型专属类别（Dense/DSA）
    renderLegend();                                    // 图例按命中模型的层型裁剪
    opts = opts || {};
    $('app').classList.add('show');
    $('gallery').style.display = 'none';
    renderGallery(app._list, vm.id);
    renderSummary();
    if (opts.select) { setSel(opts.select); }
    else {
      // 默认选中：degraded/无层 → file；whole → 主模型 chunk；run → 首 stage 首 chunk
      var rec = vm.rec;
      if (rec.form === 'whole') {
        var rk0 = rec.ranks[0].key;
        var seg0 = vm.segs.get(rk0);
        if (!seg0 || seg0.mode !== 'layered' || !seg0.passes.length) {
          setSel({ rk: rk0, kind: 'file' });
        } else {
          var pi = rec.primaryIdx != null ? rec.primaryIdx : 0;
          setSel({ rk: rk0, kind: 'pass', passIdx: pi });
        }
      } else {
        var st0 = (rec.stages || []).find(function (stage) { return vm.segs.has(stage.repKey); });
        if (!st0) {
          var first = rec.ranks.find(function (rank) { return vm.segs.has(rank.key); });
          setSel({ rk: first ? first.key : null, kind: 'file' });
        } else {
          var s0 = vm.segs.get(st0.repKey);
          if (s0 && s0.mode === 'layered') {
            var mpi = modelPassIndexes(s0)[0];
            if (mpi != null) setSel({ rk: st0.repKey, kind: 'pass', passIdx: mpi, st: st0.pp, chunkK: 1 });
            else setSel({ rk: st0.repKey, kind: 'file', st: st0.pp });
          } else setSel({ rk: st0.repKey, kind: 'file', st: st0.pp });
        }
      }
    }
  }
  /** seg 到达/新增后局部刷新（不重置选中） */
  function refreshVm() {
    if (!vm) return;
    vm._prof = null; vm._profDead = false;      // 算子明细就位 → 重建模块画像
    renderLegend();                             // 全量 seg 就位后 Hc 方案判定才可靠
    renderSummary();
    renderTree();
    renderModBar();
    renderArch();                               // 画像就绪后补每层 tooltip 耗时
    if (sel) { renderBand(); renderTable(); }
  }
  function viewGallery() {
    $('app').classList.remove('show');
    $('gallery').style.display = '';
    vm = null; sel = null; CUR_MODEL = null;
    renderGallery(app._list, null);
  }
  function exposeApp(a) { app = a; }

  /* ---------------- 初始化 ---------------- */
  function init(cb) {
    exposeApp(cb);
    $('btnAdd').onclick = function () { app.add(); };
    $('heroBtn').onclick = function () { app.add(); };
    $('btnRefresh').onclick = function () { if (app.refresh) app.refresh(); };
    $('btnDel').onclick = function () { app.delCurrent(); };
    $('btnCopyTsv').onclick = function () { exportBtn('tsv'); };
    $('btnDlCsv').onclick = function () { exportBtn('csv'); };
    $('btnDlJson').onclick = function () { exportBtn('json'); };
    // 算子表筛选输入（300ms 防抖；tblFilt 供 tableAgg/renderTable 读取）
    var filtTimer = null;
    var filtApply = function () {
      tblFilt = String($('tblFilter').value || '');
      $('tblFilterX').style.display = tblFilt ? '' : 'none';
      if (vm && sel && vm.segs.get(sel.rk)) renderTable();
    };
    $('tblFilter').addEventListener('input', function () {
      clearTimeout(filtTimer);
      filtTimer = setTimeout(filtApply, 300);
    });
    $('tblFilter').addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { clearTimeout(filtTimer); filtApply(); }
      if (e.key === 'Escape') { $('tblFilter').value = ''; filtApply(); }
    });
    $('tblFilterX').onclick = function () { $('tblFilter').value = ''; filtApply(); };
    attachBandEvents();
    window.addEventListener('resize', function () {
      if (vm && sel) renderBand();
    });
    // store 事件透传
    if (g.PA.store) {
      g.PA.store.on('quota', function (d) {
        setStatus('存储配额已用 ' + Math.round((d.pct || 0) * 100) + '%，建议删除旧数据集后重新导入。', 'bad');
      });
      g.PA.store.on('warn', function (m) { toast(String(m), 'warn'); });
    }
  }

  g.paePageContext = function () {
    if (!vm || !sel) return { ready: false };
    var ag = LAST_AG && LAST_AG.ag;
    return { ready: Boolean(ag), params: {
      dataset: vm.meta && vm.meta.name, model: vm.rec.model && vm.rec.model.id, form: vm.rec.form,
      rank: cardNameOf(rankDirOf(vm.rec, sel.rk)), cardKey: sel.rk, cards: vm.rec.ranks.length, kind: sel.kind,
      passIdx: sel.passIdx, chunkK: sel.chunkK, layerJ: sel.layerJ, stage: sel.st,
      w0: sel.w0, w1: sel.w1,
      scope: LAST_AG && LAST_AG.label, t0: LAST_AG && LAST_AG.rng.t0, t1: LAST_AG && LAST_AG.rng.t1,
    }, result: ag ? { rows: ag.nRows, totalUs: ag.totals.durTotal } : null };
  };

  return {
    init: init, mount: mount, refreshVm: refreshVm, viewGallery: viewGallery,
    renderGallery: renderGallery, setStatus: setStatus, setSel: setSel,
    currentSel: currentSel, selectBy: setSel,
    toast: toast, confirmBox: confirmBox, progressBox: progressBox,
    dialog: dialog, hideDlg: hideDlg, showDlg: showDlg,
    catOf: catOf, catColor: catColor, selLabel: selLabel,
    modelPassIndexes: modelPassIndexes, passWindowsOf: passWindowsOf, unitsOf: unitsOf
  };
});
