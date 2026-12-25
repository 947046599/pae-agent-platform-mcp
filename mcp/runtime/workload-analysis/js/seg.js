/* seg.js — Profiling 语义解析引擎（纯函数，无 DOM/IDB；window.PA.seg / Node 双挂载）
 *
 * 输入：kernel_details.csv 的行数组（rows[0]=表头）+ HeaderMap + 语义常量
 * 输出：时间归零后的层窗序列 windows[]、chunk(处理片)切分 passes[]、主模型标记 markers[]。
 * 不做模型匹配/跨卡拼接（dataset.js 职责）；不聚合统计（stats.js 职责）。
 *
 * 窗语义（阶段0 实测校准，详见 probe-report.md 结论段）：
 *   - HcPre..HcPost 一个「层窗」（DeepSeek 工具链）：实测两种形态，unitsOfWindows
 *     奇偶自适应兼容 —— 半层窗（注意力半层 / MoE 半层，严格交替，1 层 = 2 窗）或
 *     整层窗（1 层 = 1 窗，窗内含注意+MoE 两段算子）。DeepSeek-V4 起（markers.hc）
 *     另在窗内置层型证据字段（仅 scheme='hc' 产出，旧数据无证据时字段缺席、行为
 *     不变）：w.idx（含 Indexer → C4A 证据）/ w.comp（Compressor）/ w.sa（SparseAttn）
 *     / w.moeForm（MoE 实测形态 4 种），dataset.hcStructureCheck 据此按层型序校验
 *     （Indexer→C4A / Compressor→C128A，仅告警不降级匹配）。
 *   - GLM 工具链（无 Hc 标记）：按算子链切窗，两代工具链自动判别 ——
 *     A2（单 ANB 层）：Dense 层 [Slice(可选)|RmsNorm → AddRmsNormBias 后的
 *     MatmulCommon_MatMulV2] 整层单窗（role='single'）；DSA 半层
 *     [Slice(可选)|RmsNorm → QuantBatchMatmulV3] + MoE 半层 [AddRmsNormBias →
 *     MatmulCommon_MatMulV2] 对窗（role='attn'/'moe'）。
 *     A3（双 ANB 层，实测【GLM5.1】A3双机：每层 2 个 AddRmsNormBias，MM2 只在
 *     注意半层内、QBM3 每层多个，均不作边界）：注意半层 [RmsNorm → ANB#1) +
 *     后半 [ANB#1 → ANB#2]；后半含 MoE 提示 → DSA 对窗，否则 Dense 整层单窗。
 *     GLM5.2：DSA+FFN 半层界 = AddRmsNorm（非 Bias，可与 DynamicQuantV2 融合）+
 *     后半 QuantMatmul → 注意+FFN 对窗；层型证据 LightningIndexer→DSA /
 *     SparseFlashAttention 无 Indexer→SFA；ArgMax 断主模型，其后模糊 MTP
 *     （spec+brk 硬断 chunk，不并入下一 chunk）。
 *     判别依据：两个 ANB 之间无 RmsNorm（A3 每层 #1#2 相邻）→ A3 优先。
 *   - Qwen 工具链（GemmaRmsNorm + AddRmsNormBias，优先于 GLM 方案）：按模块边界切窗 ——
 *     GemmaRmsNorm 起链（主模型首层 / 投机草模型首层），相邻 AddRmsNormBias 之间为一个
 *     模块（终点 = 边界算子前一行的 Start+Duration），注意模块（GDN/GQA）与 FFN 模块
 *     严格交替对窗（role='attn'/'moe'）；ArgMaxV2 断链；Index/_compute_slot_mapping_kernel
 *     起下一主 chunk（投机 FA+FFN 不并入）。
 *     窗带 role 字段供 dataset.js 形态感知配对；Hc 方案窗 role=null。
   *   - A5-Step 工具链（首层 RmsNorm + _fused_add_rms_norm_cast_kernel 模块链，
   *     优先于 MiniMax/Qwen/GLM；step 状态机）：DSA 全注意+FFN 与 SFA 稀疏注意+MoE
   *     对窗交替；模块界 = fused（层 2 起 Q-norm 与进入 FFN/MoE 共用）；
   *     前处理 = 连续 slot_mapping ~ 首个 RmsNorm；chunk 止于下一 slot_mapping。
   *   - MiniMax 工具链（GemmaRmsNorm + AddRmsNormBias + SA 证据，优先于 Qwen 方案；mm3 状态机）：
 *     FA 全注意力层 [Gemma 对(输入norm+q norm) → FusedInfer/SwiGLU 区间] 整层单窗
 *     （role='single'）；SA 稀疏注意力层对窗 —— attn 半层 [AddRmsNormBias → ANB]
 *     （含 split_qkv/MsaIndex/SparseAttentionScore）+ moe 半层 [ANB → ANB]
 *     （MoeGatingTopK/MegaMoE）；Gemma 对 run≥3（embedding norm 紧邻 FA1 对）只标 FA
 *     窗起点，不切 chunk。ArgMaxV2 断链后首个普通 RmsNorm 开投机 MTP 单窗（short，
 *     并入本 chunk）；末 SA moe 后 ANB 止于 ArgMaxV2 → tail 尾窗（final norm + lm_head，不计层）。
   *   - chunk 切分：所有模型一律按 `_compute_slot_mapping_kernel` 切开；没有该算子 →
   *     整段同一 chunk（层间间隙 / ArgMax / MTP 都不另切）。连续多段（算子被断开成
   *     相邻片段，或时间紧挨着）合成一次切点。PP 不靠切分，而靠「相邻两次
   *     slot_mapping 之间层数 < 整模型」推断（如 27B 48 层、slot 间 12 层 → PP4）。
 *   - 短窗：窗耗时 < 该文件众数窗耗时 × shortWindowFrac(0.3) → 采样/投机解码窗（不计模型层数）；
 *     仅对无 role 的窗（Hc 方案）生效 —— GLM/Qwen 模块窗耗时天然悬殊（GDN≪FFN），
 *     采样/投机 chunk 改由 chunk 级兜底判定。
 *   - 层标记名容错：Name 精确等于或 startsWith('HcPre_')/('HcPost_')（A2 工具链哈希后缀形态）。
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.seg = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  // 模块查找：Node 直接 require；浏览器取先前 <script> 挂载的全局（工厂体内无外层 root 引用）
  var g = typeof globalThis !== 'undefined' ? globalThis
        : typeof window !== 'undefined' ? window
        : typeof self !== 'undefined' ? self : this;
  var csv = (typeof module !== 'undefined' && module.exports)
    ? require('./csv.js') : (g.PA && g.PA.csv);
  if (!csv) throw new Error('seg.js: 未找到 PA.csv（请先加载 js/csv.js）');

  /* ---------- 基础工具 ---------- */
  function pct(sortedArr, p) { // sortedArr 升序数值，p∈[0,1]，线性插值
    if (!sortedArr.length) return 0;
    var pos = (sortedArr.length - 1) * p;
    var lo = Math.floor(pos), hi = Math.ceil(pos);
    return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (pos - lo);
  }
  function median(arr) {
    if (!arr.length) return 0;
    var s = arr.slice().sort(function (a, b) { return a - b; });
    return pct(s, 0.5);
  }

  /* ---------- 标记名判定 ---------- */
  function isLayerStartName(nm, sem) {
    var v = sem.markers.layerStart.value;
    return nm === v || nm.indexOf(v + '_') === 0;
  }
  function isLayerEndName(nm, sem) {
    var v = sem.markers.layerEnd.value;
    return nm === v || nm.indexOf(v + '_') === 0;
  }
  function isMainStartName(nm, sem) { // Cast（前处理/主模型起始锚点）
    return nm.indexOf(sem.markers.mainStart.value) >= 0;
  }
  function isMainEndName(nm, sem) { // ArgMax 精确名
    return nm.indexOf(sem.markers.mainEnd.value) >= 0;
  }
  function isAnyArgMaxName(nm, sem) { // ArgMax 子串全计（旧工具链回退）
    return nm.indexOf(sem.markers.mainEndAlt.value) >= 0;
  }
  /* ---------- GLM 工具链层结构标记（markers.glm；Name 子串包含） ---------- */
  function glmCfg(sem) { return (sem.markers && sem.markers.glm) || null; }
  function isGlmSliceName(nm, sem) { // Contiguous_Slice：层起点（可选，早于 RmsNorm）
    var g = glmCfg(sem);
    return !!g && nm.indexOf(g.slice.value) >= 0;
  }
  function isGlmNormName(nm, sem) { // RmsNorm：层起点（须排除 AddRmsNorm/Bias——名内含 RmsNorm）
    var g = glmCfg(sem);
    return !!g && nm.indexOf(g.norm.value) >= 0 && nm.indexOf(g.norm.exclude) < 0;
  }
  function isGlmAddNormName(nm, sem) { // AddRmsNormBias：MoE 半层起点
    var g = glmCfg(sem);
    return !!g && nm.indexOf(g.addNorm.value) >= 0;
  }
  function isGlmFfnNormName(nm, sem) { // AddRmsNorm（非 Bias）：DSA+FFN 的 FFN 半层起点（可与 DynamicQuantV2 融合）
    var g = glmCfg(sem);
    if (!g || !g.ffnStart) return false;
    return nm.indexOf(g.ffnStart.value) >= 0 && nm.indexOf(g.ffnStart.exclude) < 0;
  }
  function isGlmFfnHintName(nm, sem) { // QuantMatmul：FFN 后半证据（非 QuantBatchMatmulV3）
    var g = glmCfg(sem);
    if (!g || !g.ffnHints) return false;
    for (var i = 0; i < g.ffnHints.length; i++) {
      if (nm.indexOf(g.ffnHints[i]) >= 0) return true;
    }
    return false;
  }
  function isGlmIndexerName(nm, sem) { // LightningIndex：模糊含 LightningIndexer
    var g = glmCfg(sem);
    return !!g && g.indexer && nm.indexOf(g.indexer.value) >= 0;
  }
  function isGlmSfaName(nm, sem) { // SparseFlashAttention：SFA/DSA 共有注意证据
    var g = glmCfg(sem);
    return !!g && g.sfa && nm.indexOf(g.sfa.value) >= 0;
  }
  function isGlmQbm3Name(nm, sem) { // QuantBatchMatmulV3：DSA 半层终点
    var g = glmCfg(sem);
    return !!g && nm.indexOf(g.attnEnd.value) >= 0;
  }
  function isGlmMm2Name(nm, sem) { // MatmulCommon_MatMulV2：层尾（Dense 整层 / MoE 半层终点）
    var g = glmCfg(sem);
    return !!g && nm.indexOf(g.tailEnd.value) >= 0;
  }
  function isGlmMoeHintName(nm, sem) { // MoE 提示算子（MoeGating/Dispatch/Combine/MegaMoE…）
    var g = glmCfg(sem);
    if (!g) return false;
    for (var i = 0; i < g.moeHints.length; i++) {
      if (nm.indexOf(g.moeHints[i]) >= 0) return true;
    }
    return false;
  }
  /* ---------- Qwen 工具链层结构标记（markers.qwen；Name 子串包含） ---------- */
  function qwenCfg(sem) { return (sem.markers && sem.markers.qwen) || null; }
  function isQwenGemmaName(nm, sem) { // GemmaRmsNorm：链起点（主模型首层/投机草模型首层）
    var q = qwenCfg(sem);
    return !!q && nm.indexOf(q.gemma.value) >= 0;
  }
  function isQwenAnbName(nm, sem) { // AddRmsNormBias：模块边界（注意/FFN 模块交替）
    var q = qwenCfg(sem);
    return !!q && nm.indexOf(q.addNorm.value) >= 0;
  }
  function isQwenFaName(nm, sem) { // FusedInferAttentionScore：全注意(GQA)；Prefill/Decode 同算子
    var q = qwenCfg(sem);
    return !!q && nm.indexOf(q.faHint.value) >= 0;
  }
  function isQwenLaName(nm, sem) { // GDN 线性注意：ChunkGateDelta/CausalConv1D/GdnUpdate
    var q = qwenCfg(sem);
    if (!q || !q.laHints) return false;
    for (var i = 0; i < q.laHints.length; i++) {
      if (nm.indexOf(q.laHints[i]) >= 0) return true;
    }
    return false;
  }
  function isQwenFfnName(nm, sem) { // Dense FFN：SwiGLU / QuantMatmul / MatMulV2
    var q = qwenCfg(sem);
    if (!q || !q.ffnHints) return false;
    for (var i = 0; i < q.ffnHints.length; i++) {
      if (nm.indexOf(q.ffnHints[i]) >= 0) return true;
    }
    return false;
  }
  function isSlotMapName(nm, sem) { // Index 后的 chunk 起点（各模型共用）
    if (!nm) return false;
    var m = (sem && sem.markers) || {};
    if (m.slotMap && nm.indexOf(m.slotMap.value) >= 0) return true;
    return !!(m.qwen && m.qwen.slotMap && nm.indexOf(m.qwen.slotMap.value) >= 0);
  }
  function isQwenSlotMapName(nm, sem) { return isSlotMapName(nm, sem); }
  /** 同一 `_compute_slot_mapping_kernel` 被工具链拆成多段时的片段间隔上限（µs）。
   *  连续（中间无其它算子）一律合成一次；中间夹了短算子但时间紧挨着也合成。 */
  var SLOT_FRAG_SLACK = 500;
  function slotMapContinues(s, lastWasSlot, runE) {
    if (lastWasSlot) return true;
    return runE != null && s <= runE + SLOT_FRAG_SLACK;
  }
  /** `_compute_slot_mapping_kernel` = 下一 Prefill chunk 或 Decode 起点
   *  （首 chunk 前处理里那次会被 applyChunkCutBreaks 因 ≤ 首窗而跳过；
   *   连续/紧挨着的断开片段只保留首段起点）。 */
  function collectChunkCuts(rowN, rowS, sem, rowD) {
    var items = [];
    for (var i = 1; i < rowN.length; i++) {
      var nm = rowN[i], s = rowS[i];
      if (!nm || isNaN(s)) continue;
      items.push({ nm: nm, s: s, e: s + ((rowD && rowD[i]) || 0), i: i });
    }
    items.sort(function (a, b) { return a.s - b.s || a.i - b.i; });
    var cuts = [];
    var lastWasSlot = false, runE = null;
    for (var j = 0; j < items.length; j++) {
      var it = items[j];
      if (isSlotMapName(it.nm, sem)) {
        if (!slotMapContinues(it.s, lastWasSlot, runE)) cuts.push(it.s);
        runE = Math.max(runE == null ? it.e : runE, it.e);
        lastWasSlot = true;
      } else {
        lastWasSlot = false;
      }
    }
    return cuts;
  }
  function applyChunkCutBreaks(wins, cuts) {
    if (!wins.length || !cuts.length) return;
    var w0s = wins[0].s;
    for (var c = 0; c < cuts.length; c++) {
      if (cuts[c] <= w0s) continue;
      for (var w = 1; w < wins.length; w++) {
        // 跳过已标投机的窗：Index+slot 常在 MTP 之前（下一步 prepare），
        // 硬断应落在投机之后的首个主模型窗，否则 3 MTP+78=81。
        if (wins[w].s >= cuts[c] && !wins[w].spec) { wins[w].brk = true; break; }
      }
    }
  }
  /** 下一主 chunk 开头误吃的 MTP：Index+slot 常在投机之前，投机窗会和后面主层
   *  粘在同一 pass。把开头最多 16 层已标 spec 的窗并回上一 pass。 */
  function isLeadSpecWin(w) {
    return !!(w && w.spec);
  }
  function peelLeadingSpecPasses(wins, passes) {
    if (!passes || passes.length < 2) return;
    for (var i = 1; i < passes.length; i++) {
      var p = passes[i], prev = passes[i - 1];
      var j = p.winLo, nLay = 0;
      while (j <= p.winHi && nLay < 16) {
        if (!isLeadSpecWin(wins[j])) break;
        j++;
        nLay++;
        if (j <= p.winHi && wins[j - 1].role === 'attn' && wins[j].role === 'moe') j++;
      }
      if (j <= p.winLo || (p.winHi - j + 1) < 16) continue;
      for (var k = p.winLo; k < j; k++) {
        wins[k].spec = true;
        wins[k].short = true;
      }
      prev.winHi = j - 1;
      prev.e = Math.max(prev.e, wins[j - 1].e);
      p.winLo = j;
      p.s = wins[j].s;
      finalizePass(prev, wins);
      finalizePass(p, wins);
    }
  }
  /** 全局投机：所有方案共用。主模型 ArgMax 之后的短尾、以及下一主 chunk 开头
   *  被 slot 提前切开的短头，标 spec（不计层）。一步 = 上一 ArgMax 后首窗 →
   *  本步 ArgMax（步内多个层起点 / Gemma / RmsNorm 不当新步）。只补尚未打 spec
   *  的窗，不改写 Qwen/GLM A3/hc/mm3 状态机已标的步号。 */
  function markSpecByArgMax(wins, passes, args) {
    if (!wins.length || !passes.length || !args || !args.length) return;
    var MAX_SPEC = 16, MIN_MAIN = 8;
    function argE(a) { return a.e != null ? a.e : a.s; }
    function argInsideWin(a, lo, hi) {
      for (var i = lo; i <= hi; i++) {
        if (a.s > wins[i].s && a.s < wins[i].e) return true;
      }
      return false;
    }
    function firstWinAfter(t, lo, hi) {
      for (var i = lo; i <= hi; i++) if (wins[i].s > t) return i;
      return hi + 1;
    }
    function lastWinAtOrBefore(t, lo, hi) {
      var last = lo - 1;
      for (var i = lo; i <= hi; i++) if (wins[i].s <= t) last = i;
      return last;
    }
    function argsBetween(t0, t1, lo, hi) {
      var out = [];
      for (var i = 0; i < args.length; i++) {
        if (argInsideWin(args[i], lo, hi)) continue;
        if (args[i].s > t0 && args[i].s <= t1) out.push(args[i]);
      }
      return out;
    }
    function markRange(lo, hi, closeArgs, preE) {
      if (hi < lo) return;
      var groups = [], g0 = lo, prevE = preE;
      for (var ai = 0; ai < closeArgs.length; ai++) {
        var a = closeArgs[ai];
        var g1 = lastWinAtOrBefore(a.s, lo, hi);
        if (g1 >= g0) {
          groups.push({ lo: g0, hi: g1, arg: a, preE: prevE });
          g0 = g1 + 1;
          prevE = argE(a);
        }
      }
      if (g0 <= hi) groups.push({ lo: g0, hi: hi, arg: null, preE: prevE });
      var step = 0;
      for (var g = 0; g < groups.length; g++) {
        var anyNew = false, w;
        for (w = groups[g].lo; w <= groups[g].hi; w++) {
          if (!wins[w].spec) { anyNew = true; break; }
        }
        if (!anyNew) continue;
        step++;
        for (w = groups[g].lo; w <= groups[g].hi; w++) {
          if (wins[w].spec) continue;
          wins[w].spec = true;
          wins[w].specStep = step;
          wins[w].short = true;
        }
        var w0 = wins[groups[g].lo];
        if (groups[g].preE != null && w0 && w0.s > groups[g].preE && w0.specPreS == null) {
          w0.specPreS = groups[g].preE;
          w0.specPreE = w0.s;
        }
        if (groups[g].arg) {
          var wL = wins[groups[g].hi], aEnd = argE(groups[g].arg);
          if (aEnd > wL.e) { wL.specPostS = wL.e; wL.specPostE = aEnd; }
        }
      }
    }
    for (var pi = 0; pi < passes.length; pi++) {
      var p = passes[pi];
      if (p.sampling) continue;
      var lo = p.winLo, hi = p.winHi;
      if (hi < lo) continue;
      var pArgs = argsBetween(wins[lo].s - 1, p.e, lo, hi);
      var tailSplit = -1, tailArg = null, ai, sp, nHead, nTail;
      for (ai = 0; ai < pArgs.length; ai++) {
        sp = firstWinAfter(argE(pArgs[ai]), lo, hi);
        nHead = sp - lo;
        nTail = hi - sp + 1;
        if (nHead >= MIN_MAIN && nTail >= 1 && nTail <= MAX_SPEC) {
          tailSplit = sp; tailArg = pArgs[ai]; break;
        }
      }
      if (tailSplit >= lo && tailSplit <= hi) {
        // 步末 ArgMax 必须落在投机窗开始之后（主采样多余 ArgMax 常夹在主模型与尾窗之间）
        var tailClose = argsBetween(wins[tailSplit].s, p.e, lo, hi);
        if (tailClose.length) markRange(tailSplit, hi, tailClose, argE(tailArg));
      }
      var leadSplit = -1, leadArg = null;
      for (ai = 0; ai < pArgs.length; ai++) {
        sp = firstWinAfter(argE(pArgs[ai]), lo, hi);
        nHead = sp - lo;
        nTail = hi - sp + 1;
        if (nHead >= 1 && nHead <= MAX_SPEC && nTail >= MIN_MAIN) {
          leadSplit = sp; leadArg = pArgs[ai];
        }
      }
      if (leadSplit > lo) {
        var leadClose = argsBetween(wins[lo].s, leadArg.s, lo, hi);
        if (leadClose.length) markRange(lo, leadSplit - 1, leadClose, null);
      }
    }
  }
  function isQwenMoeHintName(nm, sem) { // MoE 证据算子（MoeGatingTopK/Unpermute/Dispatch/Combine/MegaMoE）
    var q = qwenCfg(sem);
    if (!q || !q.moeHints) return false;
    for (var i = 0; i < q.moeHints.length; i++) {
      if (nm.indexOf(q.moeHints[i]) >= 0) return true;
    }
    return false;
  }
  /* ---------- MiniMax-M3 工具链层结构标记（markers.mm3；Name 子串包含） ---------- */
  function mm3Cfg(sem) { return (sem.markers && sem.markers.mm3) || null; }
  function isMm3GemmaName(nm, sem) { // GemmaRmsNorm：FA 层起点对 / embedding norm
    var c = mm3Cfg(sem);
    return !!c && nm.indexOf(c.gemma.value) >= 0;
  }
  function isMm3AnbName(nm, sem) { // AddRmsNormBias：SA 半层边界 / FA 层内残差
    var c = mm3Cfg(sem);
    return !!c && nm.indexOf(c.addNorm.value) >= 0;
  }
  function isMm3FaName(nm, sem) { // FusedInferAttentionScore：FA/投机层 GQA 证据
    var c = mm3Cfg(sem);
    return !!c && nm.indexOf(c.faHint.value) >= 0;
  }
  function isMm3SaName(nm, sem) { // SA 证据算子（split_qkv_rmsnorm_rope / MsaIndex / SparseAttentionScore）
    // Qwen3.5-27B 投机用 split_qkv_rmsnorm_mrope：含子串 rope 但不是 MiniMax SA
    if (!nm || nm.indexOf('mrope') >= 0) return false;
    var c = mm3Cfg(sem);
    if (!c || !c.saHints) return false;
    for (var i = 0; i < c.saHints.length; i++) {
      if (nm.indexOf(c.saHints[i]) >= 0) return true;
    }
    return false;
  }
  function isMm3MoeHintName(nm, sem) { // MoE 证据算子（MoeGatingTopK/Unpermute/DispatchFFNCombine/MegaMoE…）
    var c = mm3Cfg(sem);
    if (!c || !c.moeHints) return false;
    for (var i = 0; i < c.moeHints.length; i++) {
      if (nm.indexOf(c.moeHints[i]) >= 0) return true;
    }
    return false;
  }
  /* ---------- A5-Step 工具链层结构标记（markers.step；Name 子串包含） ---------- */
  function stepCfg(sem) { return (sem.markers && sem.markers.step) || null; }
  function isStepFusedName(nm, sem) { // _fused_add_rms_norm_cast_kernel：模块界
    var c = stepCfg(sem);
    return !!c && !!nm && nm.indexOf(c.fused.value) >= 0;
  }
  function isStepLayerNormName(nm, sem) { // 首层 Q 的 RmsNorm（排除融合核 / AddRmsNorm / Gemma）
    if (!nm || !stepCfg(sem)) return false;
    if (nm.indexOf('RmsNorm') < 0) return false;
    if (nm.indexOf('fused_add_rms_norm') >= 0) return false;
    if (nm.indexOf('AddRmsNorm') >= 0) return false;
    if (nm.indexOf('GemmaRmsNorm') >= 0) return false;
    return true;
  }
  function isStepRopeName(nm, sem) { // _split_qkv_norm_rope_192_kernel：方案证据
    var c = stepCfg(sem);
    return !!c && !!nm && nm.indexOf(c.rope.value) >= 0;
  }
  function isStepDsaName(nm, sem) { // FusedInferAttentionScore：DSA 全注意
    var c = stepCfg(sem);
    return !!c && !!nm && nm.indexOf(c.dsaAttn.value) >= 0;
  }
  function isStepSfaName(nm, sem) { // SFA 注意证据（indexer / csa / sparse_attn_prefill）
    var c = stepCfg(sem);
    if (!c || !c.sfaHints || !nm) return false;
    for (var i = 0; i < c.sfaHints.length; i++) {
      if (nm.indexOf(c.sfaHints[i]) >= 0) return true;
    }
    return false;
  }
  function isStepFfnName(nm, sem) { // _swiglustep_kernel：DSA Dense FFN
    var c = stepCfg(sem);
    if (!c || !c.ffnHints || !nm) return false;
    for (var j = 0; j < c.ffnHints.length; j++) {
      if (nm.indexOf(c.ffnHints[j]) >= 0) return true;
    }
    return false;
  }
  function isStepMoeHintName(nm, sem) { // SFA 后半 MoE 证据
    var c = stepCfg(sem);
    if (!c || !c.moeHints || !nm) return false;
    for (var k = 0; k < c.moeHints.length; k++) {
      if (nm.indexOf(c.moeHints[k]) >= 0) return true;
    }
    return false;
  }
  function stepMoeFormEv(nm, ev, sem) {
    var c = stepCfg(sem);
    moeFormEv(nm, ev, c && c.moeForms);
  }
  /* ---------- DeepSeek 工具链层型证据标记（markers.hc；Name 子串包含） ----------
   * HcPre/HcPost 层窗（黑盒）内的层型/MoE 证据算子（DeepSeek-V4-Flash/Pro）：
   *   preStart   aclnnIndex_IndexAiCore_Index：前处理锚（IndexCheck 名不含该子串，
   *              天然消歧；dataset 前处理锚点用，缺则回退 Cast）；
   *   indexer    VllmQuantLightningIndexer 等：C4A 层证据（aclnnIndex_Index* 前处理
   *              算子无 'Indexer' 子串且在层窗外，双重防误判）；
   *   compressor Compressor：C4A/C128A 层证据（C128A 与 C4A 的区别 = 无 Indexer）；
   *   sparseAttn SparseAttn：SWA/C4A/C128A 共有注意证据；
   *   moeHints   MoE 证据算子（供窗级 moe 归类）；
   *   moeForms   MoE 实测形态判定（窗内小写包含，见 hcMoeFormEv）——4 种：MegaMoE
   *              全融合 / MoeTokenUnpermute / DispatchFFNCombine / Dispatch+Combine
   *              两算子（= MC2 未启用），聚合为 w.moeForm 供 dataset/UI 展示。 */
  function hcCfg(sem) { return (sem.markers && sem.markers.hc) || null; }
  function isHcPreStartName(nm, sem) { // aclnnIndex_IndexAiCore_Index：前处理锚
    var c = hcCfg(sem);
    return !!c && nm.indexOf(c.preStart.value) >= 0;
  }
  function isHcIndexerName(nm, sem) { // Indexer：C4A 层证据
    var c = hcCfg(sem);
    return !!c && nm.indexOf(c.indexer.value) >= 0;
  }
  function isHcCompressorName(nm, sem) { // Compressor：C4A/C128A 层证据
    var c = hcCfg(sem);
    return !!c && nm.indexOf(c.compressor.value) >= 0;
  }
  function isHcSparseAttnName(nm, sem) { // SparseAttn：三类层共有注意证据
    var c = hcCfg(sem);
    return !!c && nm.indexOf(c.sparseAttn.value) >= 0;
  }
  function isHcMoeHintName(nm, sem) { // MoE 证据算子（4 形态 + MoeGatingTopK）
    var c = hcCfg(sem);
    if (!c || !c.moeHints) return false;
    for (var i = 0; i < c.moeHints.length; i++) {
      if (nm.indexOf(c.moeHints[i]) >= 0) return true;
    }
    return false;
  }
  function lcAny(lc, arr) { // 小写子串包含（moeForms 等大小写不敏感判定用）
    if (!arr) return false;
    for (var i = 0; i < arr.length; i++) {
      if (lc.indexOf(String(arr[i]).toLowerCase()) >= 0) return true;
    }
    return false;
  }
  /** MoE 形态证据行内归类（moeForms 小写包含；ev 就地置位）。
   *  行内按序先命中先归：DispatchFFNCombine 名内同时含 Dispatch/Combine 子串，
   *  须先于两者判定，避免全融合单算子被误记两算子形态。窗级优先级见下方
   *  窗证据扫描（MegaMoE > MoeTokenUnpermute > DispatchFFNCombine > Dispatch+Combine）。 */
  function moeFormEv(nm, ev, forms) {
    if (!forms) return;
    var lc = nm.toLowerCase();
    if      (lcAny(lc, forms.mega))        ev.mega = true;
    else if (lcAny(lc, forms.unpermute))   ev.unp = true;
    else if (lcAny(lc, forms.dispatchFfn)) ev.dfc = true;
    else if (lcAny(lc, forms.dispatch))    ev.disp = true;
    else if (lcAny(lc, forms.combine))     ev.comb = true;
  }
  function hcMoeFormEv(nm, ev, sem) {
    var c = hcCfg(sem);
    moeFormEv(nm, ev, c && c.moeForms);
  }
  function glmMoeFormEv(nm, ev, sem) {
    var g = glmCfg(sem);
    moeFormEv(nm, ev, g && g.moeForms);
  }

  /* 半层窗类型提示（仅用于配对校验与未知模型灰字猜测；不做结构断言）。
   * 命中关键字从 kernel Name 里查（小写 contains）。 */
  var KIND_HINTS = {
    attn: ['sparseattn', 'flashattention', 'fmha', 'pagedattention', 'attention',
           'transposebatchmatmul', 'compressor', 'partialrotary', 'mladecode',
           'rotary', 'c4attention', 'lightningindexer', 'sparseflashattention',
           'fusedinferattention', 'chunkgate', 'gateddelta', 'causalconv1d', 'gdnupdate',
           'sparse_attn_prefill', 'indexer_qkz'],
    moe:  ['megamoe', 'moegating', 'experts', 'dequantswiglu', 'groupedmatmulswiglu',
           'gatedffn', 'ffnexperts', 'moegatingtopk', 'dispatchffncombine',
           'swiglustep', 'groupedmatmul']
  };

  /** 判定一个窗的类型：统计窗内 kernel 命中的 attn/moe 提示数 */
  function windowKindHint(nameHits /* {name: count} 或 iterator */) {
    var a = 0, m = 0;
    for (var nm in nameHits) {
      var lc = nm.toLowerCase();
      for (var i = 0; i < KIND_HINTS.attn.length; i++) {
        if (lc.indexOf(KIND_HINTS.attn[i]) >= 0) { a++; break; }
      }
      for (var j = 0; j < KIND_HINTS.moe.length; j++) {
        if (lc.indexOf(KIND_HINTS.moe[j]) >= 0) { m++; break; }
      }
    }
    if (m >= a && m > 0) return 'moe';
    if (a > 0) return 'attn';
    return null;
  }

  /** noMarkers 自诊断警告：标记普查 + 四方案成立条件 + 近似命中提示
   * probe = {hc, gemma, norm, anb, qbm3, tail, mm3Sa}（Name 子串命中行数；norm 不含 Gemma/Anb）。
   * 目的：导入后「未识别出模型结构」时，界面直接给出缺哪类标记 / 为何链不成立。 */
  function noMarkersWarnings(probe, scheme) {
    var found = [];
    if (probe.hc) found.push('HcPre/HcPost×' + probe.hc);
    if (probe.gemma) found.push('GemmaRmsNorm×' + probe.gemma);
    if (probe.norm) found.push('RmsNorm×' + probe.norm);
    if (probe.anb) found.push('AddRmsNormBias×' + probe.anb);
    if (probe.qbm3) found.push('QuantBatchMatmulV3×' + probe.qbm3);
    if (probe.tail) found.push('MatmulCommon_MatMulV2×' + probe.tail);
    if (probe.mm3Sa) found.push('SA证据(MsaIndex/SparseAttention…)×' + probe.mm3Sa);
    if (probe.stepFused) found.push('fused_add_rms_norm_cast×' + probe.stepFused);
    if (probe.stepSfa) found.push('SFA证据(sparse_attn/indexer_qkz)×' + probe.stepSfa);
    if (probe.stepRope) found.push('split_qkv_norm_rope_192×' + probe.stepRope);
    var ws = [];
    var schemeTxt = scheme === 'hc' ? 'HcPre/HcPost' : scheme === 'step' ? 'A5-Step 模块链'
      : scheme === 'mm3' ? 'MiniMax 模块链' : scheme === 'qwen' ? 'Qwen 模块链' : 'GLM 算子链';
    ws.push(scheme
      ? '已按' + schemeTxt + '方案解析但未切出层窗（链序不完整或标记未配对），按无分层退化形态处理'
      : '未找到 HcPre/HcPost 或 A5-Step/GLM/Qwen/MiniMax 层结构标记，按无分层退化形态处理');
    ws.push(found.length
      ? '标记普查（Name 子串命中行数）：' + found.join('、')
      : '五套方案标记（HcPre/HcPost、fused_add_rms_norm_cast、GemmaRmsNorm、RmsNorm、AddRmsNormBias、MatmulCommon_MatMulV2）均未出现');
    if (!scheme) { // 近似命中：标记存在但组合不齐 → 指明哪条链差什么
      if (probe.stepFused && !probe.stepSfa && !probe.stepRope) ws.push('fused_add_rms_norm_cast 有而 split_qkv_norm_rope_192 / SFA 证据缺 → A5-Step 模块链不成立');
      if (probe.gemma && probe.anb && !probe.mm3Sa) ws.push('GemmaRmsNorm+AddRmsNormBias 有而 SA 证据（split_qkv/MsaIndex/SparseAttentionScore）缺 → MiniMax 模块链不成立（退 Qwen 模块链）');
      if (probe.gemma && !probe.anb) ws.push('GemmaRmsNorm 有而 AddRmsNormBias 缺 → Qwen/MiniMax 模块链不成立');
      if (probe.norm && probe.anb && !probe.tail) ws.push('RmsNorm+AddRmsNormBias 有而尾算子 MatmulCommon_MatMulV2 缺 → GLM 算子链不成立');
    }
    ws.push('分层规则（满足其一）：① HcPre/HcPost 成对；② fused_add_rms_norm_cast + rope/SFA 证据齐（A5-Step 模块链）；' +
      '③ GemmaRmsNorm+AddRmsNormBias+SA 证据齐（MiniMax 模块链）；' +
      '④ GemmaRmsNorm+AddRmsNormBias 齐（Qwen3.5 模块链）；' +
      '⑤ RmsNorm+AddRmsNormBias+MatmulCommon_MatMulV2 齐（GLM A2 算子链）；' +
      '⑥ RmsNorm+相邻双 AddRmsNormBias（GLM A3 层链，见 markers.glm 注释）。算子名按 js/models.js ' +
      'SEMANTICS.markers 区分大小写子串匹配，不同版本工具链算子名不符时在该处校准');
    return ws;
  }

  /* ---------- GLM 算子链状态机 ----------
   * 输入：时间序事件（k 6..11；3/4/5 已另行收集）+ 行时长表。
   * 产窗规则（对齐 GLM5.1 kernel_details.csv 实测语义）：
   *   Dense 层（单窗整层） ：[Slice(可选)|RmsNorm 起 → AddRmsNormBias 之后的
   *     MatmulCommon_MatMulV2 止]，role='single'；
   *   DSA 半层（注意）     ：[Slice(可选)|RmsNorm 起 → QuantBatchMatmulV3 止]，role='attn'；
   *   MoE 半层             ：[AddRmsNormBias 起 → MatmulCommon_MatMulV2 止]，role='moe'。
   * 判别：QBM3 出现在 AddRmsNormBias 之前 ⇒ DSA+MoE 对窗层；未出现 ⇒ Dense 候选，
   *   此时若 AddRmsNormBias 之后见 MoE 提示算子（MoeGating/Dispatch/Combine/MegaMoE）
   *   则按「QBM3 缺失的 DSA 层」回退（注意半层止于 AddRmsNormBias 起点），否则 Dense 单窗。
   * 兜底：层尾 MM2 缺失 → 以下一层起点（或文件末行）封窗并记警告。 */
  function glmChainWindows(evs, rowS, rowD, warnings) {
    var wins = [];
    var pend = null;    // {s, ri} 当前层起点（Slice/RmsNorm，先到者）
    var moeS = null;    // {s, ri} AddRmsNormBias / AddRmsNorm（后半起点）
    var denseP = null;  // {s, ri} 无 QBM3 层的起点（Dense / DSA+FFN 候选）
    var moeHint = false;
    var ffnHint = false; // QuantMatmul 或 FFN-norm 切分 → 注意+FFN 对窗（GLM5.2）
    function endOf(e) { return e.s + (rowD[e.ri] || 0); }
    function pushW(s0, ri0, e1, role, ffn) {
      var e = endOf(e1);
      var w = { k: wins.length, s: s0, e: e, d: e - s0, short: false,
                kind: null, role: role, preIdx: ri0, postIdx: e1.ri };
      if (ffn) w.ffn = true;
      wins.push(w);
    }
    function pushWEnd(s0, ri0, eVal, ri1, role, ffn) { // 显式终点（回退/兜底用）
      var w = { k: wins.length, s: s0, e: eVal, d: eVal - s0, short: false,
                kind: null, role: role, preIdx: ri0, postIdx: ri1 };
      if (ffn) w.ffn = true;
      wins.push(w);
    }
    function isFfnPair() { return ffnHint && !moeHint; }
    /** 封窗（尾算子 MM2 到达）：按 QBM3/MoE 提示判别 Dense 单窗或 DSA+MoE/FFN 对窗 */
    function closeAtTail(ev) {
      if (denseP) {
        if ((moeHint || ffnHint) && moeS) { // QBM3 缺失的 DSA 层 / DSA+FFN：注意半层止于后半起点
          pushWEnd(denseP.s, denseP.ri, moeS.s, moeS.ri, 'attn');
          pushW(moeS.s, moeS.ri, ev, 'moe', isFfnPair());
        } else {
          pushW(denseP.s, denseP.ri, ev, 'single'); // Dense 整层单窗
        }
      } else if (moeS) {
        pushW(moeS.s, moeS.ri, ev, 'moe', isFfnPair());
      } else if (pend) { // 罕见：无 AddRmsNormBias 直接层尾 → 按整层单窗
        pushW(pend.s, pend.ri, ev, 'single');
      }
      pend = null; moeS = null; denseP = null; moeHint = false; ffnHint = false;
    }
    /** 兜底封窗（下一层起点/文件末行）：t 为终点时刻 */
    function closeFallback(t, riRef, warn) {
      if (warn) warnings.push('GLM 层尾缺 MatmulCommon_MatMulV2，已按后续边界兜底封窗');
      if (denseP) {
        if ((moeHint || ffnHint) && moeS) {
          pushWEnd(denseP.s, denseP.ri, moeS.s, moeS.ri, 'attn');
          pushWEnd(moeS.s, moeS.ri, t, riRef, 'moe', isFfnPair());
        } else pushWEnd(denseP.s, denseP.ri, t, riRef, 'single');
      } else if (moeS) pushWEnd(moeS.s, moeS.ri, t, riRef, 'moe', isFfnPair());
      else if (pend) pushWEnd(pend.s, pend.ri, t, riRef, 'attn');
      pend = null; moeS = null; denseP = null; moeHint = false; ffnHint = false;
    }
    for (var i = 0; i < evs.length; i++) {
      var ev = evs[i];
      if (ev.k === 6) { // Contiguous_Slice：层起点（早于 RmsNorm；重复以先者为准）
        if (!pend && !denseP && !moeS) pend = { s: ev.s, ri: ev.ri, fromSlice: true };
      } else if (ev.k === 7) { // RmsNorm：层起点（首个；层内多次 RmsNorm/前置 Slice 以最早者为准）
        if (denseP || moeS) closeFallback(ev.s, ev.ri, true); // 前层尾未封 → 兜底
        if (!pend) pend = { s: ev.s, ri: ev.ri };
      } else if (ev.k === 9) { // QuantBatchMatmulV3：DSA 半层终点
        if (pend) { pushW(pend.s, pend.ri, ev, 'attn'); pend = null; }
      } else if (ev.k === 8 || ev.k === 14) { // AddRmsNormBias / AddRmsNorm：后半起点
        moeS = { s: ev.s, ri: ev.ri };
        if (pend) { denseP = { s: pend.s, ri: pend.ri }; pend = null; }
        moeHint = false;
        if (ev.k === 14) ffnHint = true;
      } else if (ev.k === 11) { // MoE 提示算子：后半出现才算
        if (moeS) moeHint = true;
      } else if (ev.k === 15) { // QuantMatmul：FFN 后半证据
        if (moeS) ffnHint = true;
      } else if (ev.k === 10) { // MatmulCommon_MatMulV2：层尾
        closeAtTail(ev);
      }
      // A2 不以 ArgMax 封层：末层缺 MM2 仍走文件最大行兜底（GLM5.1 口径）。
      // 主 ArgMax 后的投机由全局 markSpecByArgMax 补标（与 A3/Qwen/hc/mm3 同一规则）。
    }
    // 末层缺 MM2 → 文件最大行结束（Start+Duration）兜底
    if (pend || denseP || moeS) {
      var maxE = -Infinity, maxRi = 0;
      for (var r = 1; r < rowS.length; r++) {
        if (isNaN(rowS[r]) || rowD[r] == null) continue;
        var e2 = rowS[r] + rowD[r];
        if (e2 > maxE) { maxE = e2; maxRi = r; }
      }
      if (maxE === -Infinity) maxE = moeS ? moeS.s : (denseP ? denseP.s : pend.s);
      closeFallback(maxE, maxRi, true);
    }
    return wins;
  }

  /* ---------- GLM A3 工具链状态机（双 AddRmsNormBias 层链） ----------
   * A3 实测（【GLM5.1】Prefill-PP4DP1TP8-A3双机，b46c2537…×2）：与 A2 算子链同源
   * 不同形——每层 2 个 AddRmsNormBias（后注意 #1 / 后 FFN·MoE #2）；
   * MatmulCommon_MatMulV2（A2 名）改名 MatMulCommon_MatMulV2 且只出现于注意半层
   * 内部（不再作层尾）；QuantBatchMatmulV3 每层多个（不再作半层终点）；层首 Slice
   * 同样层中间出现（起点只能用 RmsNorm）。
   * 产窗规则：
   *   层起点 = RmsNorm 族算子（层内后续 RmsNorm 族如 KvRmsNormRopeCache 以首个为准）；
   *   注意半层 = [层起 → AddRmsNormBias#1 起)，后半 = [#1 → #2 止]（#1 归后半首算子）；
   *   后半内出现 MoE 提示算子 → DSA+MoE 对窗（attn+moe）；无 → Dense 整层单窗。
   * 兜底：#2 缺失（每 chunk 末层实测即无，#1 后直接跨机通信间隙进入下一 chunk）→ 以下一层
   *   RmsNorm 或文件末封窗，终点取最近标记算子结束（通信间隙不入层窗）；
   *   孤立 RmsNorm（无 ANB 边界）不成层，防伪窗。
   * ArgMax 断主模型：其后窗标 spec（MTP，不计层）且首窗 brk 硬断 chunk，避免投机层
   *   并入下一 chunk（78+MTP=81 导致整模型未识别）。下一 chunk 起点 =
   *   Index 后的 _compute_slot_mapping_kernel（不用 Cast：Cast 可夹在 ArgMax 与 MTP 之间）。 */
  function glmA3ChainWindows(evs, rowS, rowD, warnings) {
    var wins = [];
    var pend = null;      // {s, ri} 层起点（首个 RmsNorm 族算子 / 层起 ANB）
    var anb1 = null;      // {s, ri} 半层界（ANB#1 或 AddRmsNorm FFN 起）
    var moeHint = false;  // 后半内 MoE 提示算子
    var ffnHint = false;  // 后半 QuantMatmul / FFN-norm 切分
    var ffnSplit = false; // #1 是 AddRmsNorm（非 Bias）→ DSA+FFN
    var lastMk = null;    // {e, ri} 最近标记算子结束（兜底封窗终点）
    var afterMain = false; // 已过主模型 ArgMax → 后续窗为 MTP 投机
    var pendingBrk = false; // ArgMax / 下一 chunk 前处理后，新层首窗硬断 chunk
    var specStep = 0;
    var specFrom = 0;
    var nSpecLayers = 0;  // 本段已标 MTP 层数（上限防 runaway）
    var MAX_MTP_LAYERS = 8;
    function endOf(e) { return e.s + (rowD[e.ri] || 0); }
    function pushW(s0, ri0, e1, ri1, role, ffn) {
      var w = { k: wins.length, s: s0, e: e1, d: e1 - s0, short: false,
                kind: null, role: role, preIdx: ri0, postIdx: ri1 };
      if (ffn) w.ffn = true;
      wins.push(w);
    }
    function markSpecRange(lo, hi, step, arg) { // [lo, hi) 标投机步
      if (hi <= lo || !step) return;
      var w0 = wins[lo], wL = wins[hi - 1];
      for (var i = lo; i < hi; i++) {
        wins[i].spec = true;
        wins[i].specStep = step;
        wins[i].short = true;
      }
      if (arg && arg.e > wL.e) { wL.specPostS = wL.e; wL.specPostE = arg.e; }
      if (lo === specFrom && w0 && lastArgE != null && w0.s > lastArgE) {
        w0.specPreS = lastArgE;
        w0.specPreE = w0.s;
      }
    }
    var lastArgE = null;
    function isFfnPair() { return (ffnHint || ffnSplit) && !moeHint; }
    /** 新封层窗：MTP 标 spec + 首窗 brk。ArgMax 后仅 MoE 层算投机；
     *  无 MoE 的层（DSA+FFN 对窗或未切开的单窗）= 下一主 chunk。 */
    function stampNew(from, wasMoe) {
      if (from >= wins.length) return;
      if (afterMain && !wasMoe) {
        if (from > specFrom) {
          specStep++;
          markSpecRange(specFrom, from, specStep, null);
        }
        afterMain = false;
        nSpecLayers = 0;
        wins[from].brk = true;
        pendingBrk = false;
        specFrom = wins.length;
        return;
      }
      if (pendingBrk) { wins[from].brk = true; pendingBrk = false; }
      if (!afterMain) return;
      nSpecLayers++;
      for (var si = from; si < wins.length; si++) {
        wins[si].spec = true;
        wins[si].short = true;
        wins[si].specStep = specStep + 1;
        if (si === from && lastArgE != null && wins[si].s > lastArgE) {
          wins[si].specPreS = lastArgE;
          wins[si].specPreE = wins[si].s;
        }
      }
      if (nSpecLayers >= MAX_MTP_LAYERS) {
        afterMain = false;
        pendingBrk = true;
        nSpecLayers = 0;
        specFrom = wins.length;
      }
    }
    function closeLayer(endVal, riEnd) { // ANB#2 / QuantMatmul / 兜底封层
      var from = wins.length;
      var wasMoe = moeHint;
      var wasFfn = isFfnPair();
      if (anb1 && pend) {
        if (moeHint || ffnHint || ffnSplit) {
          pushW(pend.s, pend.ri, anb1.s, anb1.ri, 'attn');
          pushW(anb1.s, anb1.ri, endVal, riEnd, 'moe', wasFfn);
        } else {       // Dense 整层单窗（后半无 MoE/FFN 证据）
          pushW(pend.s, pend.ri, endVal, riEnd, 'single');
        }
      } else if (anb1) { // 罕见：层起缺失只有后半
        pushW(anb1.s, anb1.ri, endVal, riEnd, 'moe', wasFfn);
      }
      pend = null; anb1 = null; moeHint = false; ffnHint = false; ffnSplit = false;
      stampNew(from, wasMoe);
    }
    function onArgMax(ev) {
      if (pend || anb1) closeLayer(lastMk ? lastMk.e : ev.s, lastMk ? lastMk.ri : ev.ri);
      var argE = endOf(ev);
      if (afterMain) {
        specStep++;
        markSpecRange(specFrom, wins.length, specStep, { e: argE });
      }
      afterMain = true;
      pendingBrk = true;
      lastArgE = argE;
      specFrom = wins.length;
      nSpecLayers = 0;
    }
    function onNewMainPre(ev) { // Index / slot_mapping：下一主 chunk 前处理
      if (!afterMain) return;
      if (pend || anb1) closeLayer(lastMk ? lastMk.e : ev.s, lastMk ? lastMk.ri : ev.ri);
      if (wins.length > specFrom) {
        // MTP 已开始：这是下一主 chunk 的 Index/slot，收口投机
        specStep++;
        markSpecRange(specFrom, wins.length, specStep, null);
        afterMain = false;
        nSpecLayers = 0;
        specFrom = wins.length;
      }
      // MTP 尚未开始（Index/slot 夹在 ArgMax 与投机之间）：保持 afterMain，
      // 后续 MTP 仍标 spec；pendingBrk 给投机之后的首个主层。
      pendingBrk = true;
    }
    for (var i = 0; i < evs.length; i++) {
      var ev = evs[i];
      if (ev.k === 4 || ev.k === 5) { // ArgMax：主模型止 / 一次投机步止
        onArgMax(ev);
        continue;
      }
      if (ev.k === 13 || ev.k === 16) { // Index / slot_mapping → 下一主 chunk（不用 Cast：Cast 常夹在 ArgMax 与 MTP 之间，会把投机并进下一 chunk）
        if (ev.k === 16) {
          var prevSlotEv = null;
          for (var ps = i - 1; ps >= 0; ps--) {
            if (evs[ps].k === 16) { prevSlotEv = evs[ps]; break; }
          }
          if (prevSlotEv) {
            var pe = prevSlotEv.s + (rowD[prevSlotEv.ri] || 0);
            if (evs[i - 1].k === 16 || ev.s <= pe + SLOT_FRAG_SLACK) continue;
          }
        }
        onNewMainPre(ev);
        continue;
      }
      if (ev.k === 7) { // RmsNorm：层起点（前层 #2 缺 → 兜底封层；首个为准）
        if (anb1) closeLayer(lastMk ? lastMk.e : ev.s, lastMk ? lastMk.ri : ev.ri);
        if (!pend) pend = { s: ev.s, ri: ev.ri };
      } else if (ev.k === 8 || ev.k === 14) { // ANB / AddRmsNorm：无 pend = 层起；有 pend = #1 半层界 / #2 层尾
        if (!pend) {
          pend = { s: ev.s, ri: ev.ri };
          if (ev.k === 14) ffnSplit = true;
        } else if (!anb1) {
          anb1 = { s: ev.s, ri: ev.ri };
          moeHint = false; ffnHint = false;
          if (ev.k === 14) ffnSplit = true;
        } else closeLayer(endOf(ev), ev.ri);
      } else if (ev.k === 11) { // MoE 提示：#1 之后出现才算
        if (anb1) moeHint = true;
      } else if (ev.k === 15) { // QuantMatmul：FFN 后半；亦为 GLM5.2 对窗层尾（下一层起 ANB 不再当 #2）
        if (anb1) ffnHint = true;
        if (pend && anb1 && (ffnSplit || moeHint)) closeLayer(endOf(ev), ev.ri);
      }
      // k6 Slice / k9 QBM3 / k10 MM2：A3 不作边界，仅推进兜底终点
      if ((ev.k >= 6 && ev.k <= 11) || ev.k === 14 || ev.k === 15) {
        var e2 = endOf(ev);
        if (!lastMk || e2 > lastMk.e) lastMk = { e: e2, ri: ev.ri };
      }
    }
    if (pend || anb1) { // 文件末层兜底
      var endF = lastMk ? lastMk.e : (anb1 ? anb1.s : pend.s);
      closeLayer(endF, lastMk ? lastMk.ri : (anb1 ? anb1.ri : pend.ri));
    }
    if (afterMain && wins.length > specFrom) { // 末步无收尾 ArgMax 仍标投机（模糊）
      specStep++;
      markSpecRange(specFrom, wins.length, specStep, null);
    }
    return wins;
  }

  /* ---------- Qwen 算子链状态机（模块边界切窗） ----------
   * 输入：行名/归零 start/时长表 + 语义常量（文件按时间序；逐行扫描）。
   * 产窗规则（对齐 Qwen3.5-27B kernel_details.csv）：
   *   前处理 = IndexAiCore_Index ~ 链首 GemmaRmsNorm（缺 Index 回退 Cast）；
   *   chunk 起点 = `_compute_slot_mapping_kernel`（硬断；连续/断开片段合成一次；
   *     层内 IndexAiCore_Index 不断链）；
   *   链起点 = GemmaRmsNorm（仅第 1 层注意；层 2 起注意以 AddRmsNormBias 起）；
   *   模块边界 = AddRmsNormBias：注意（GDN LA / GQA FA）与 FFN/MoE 严格交替；
   *   周期 = [LA×3 + FA×1]：27B 重复 12 次、3.6-27B 重复 16 次、35B 重复 10 次；
   *     FA = 窗内 FusedInferAttentionScore（Prefill / Decode 同算子）；
   *   LA = 窗内 ChunkGateDelta/ChunkGatedDelta + CausalConv1D/CausalConv1d +
   *     fused_gdn_gating / recompute_w_u_fwd（la 标记）；
   *   FFN = 窗内 SwiGLU/QuantMatmul/MatMul（ffn 标记）；MoE 证据算子 → moe 标记；
   *   后处理 = 链末奇数模块 AddRmsNormBias ~ ArgMaxV2（tail，不计层）；
   *   ArgMaxV2 断链；投机：主模型完整 FFN 对之后的 GemmaRmsNorm 起（ArgMax 可在草稿后），
   *     一步 = GemmaRmsNorm → ArgMaxV2；一步内多个 GemmaRmsNorm 并入同一注意窗
   *     （单独 Gemma 窗不得另计层）；不得并入下一主 chunk 层数。
   *     无逐步 ArgMax 的短草稿同样标 spec。slot_mapping 只切下一主 chunk，不结束投机区。 */
  function qwenChainWindows(rowN, rowS, rowD, sem, warnings) {
    var wins = [];
    var chain = false;      // 处于一条 GemmaRmsNorm 起的链（主模型 / 投机链）
    var cur = null;         // 当前模块 { s, ri, role, maxE, fa, moe, brk }
    var lastRole = null;    // 链内上一模块角色（交替依据）
    var pendingBrk = false; // ArgMax / Index 之后的新链首窗硬断 chunk
    var prevSlot = false;   // 上一行已是 slot_mapping（连续片段）
    var slotRunE = null;    // 当前 slot 片段 run 的结束时刻
    var chainWin0 = 0;      // 当前链首窗下标（奇偶计数判模型尾）
    var sawMain = false;    // 已收过长于 MTP 草稿的主模型链
    var afterMain = false;  // 主模型 ArgMax 之后：直到下一条长主链都是投机区
    var specStep = 0;       // FA+MoE / FA+FFN 投机步序号（1 起）
    var lastArgE = null;    // 上一 ArgMax 结束（下一步前处理起点）
    var MAX_SPEC_WINS = 16; // 投机一步最多窗数（长于这 = 下一主模型）
    function closeAt(endVal, riEnd) {
      if (!cur) return;
      var e = Math.min(cur.maxE, endVal); // 不越过下一模块起点
      if (e < cur.s) e = cur.s;
      wins.push({ k: wins.length, s: cur.s, e: e, d: e - cur.s, short: false,
                  kind: null, role: cur.role, fa: !!cur.fa, moe: !!cur.moe,
                  la: !!cur.la, ffn: !!cur.ffn, brk: !!cur.brk,
                  preIdx: cur.ri, postIdx: riEnd });
      cur = null;
    }
    function closeChainTail() { // 链收尾奇偶判定（见上注）：奇数链末模块 = 模型尾
      var nChain = wins.length - chainWin0;
      if (nChain >= 3 && (nChain % 2) === 1) wins[wins.length - 1].tail = true;
    }
    function markSpecWins(lo, hi, step, argS, argE) {
      for (var i = lo; i <= hi; i++) {
        wins[i].spec = true;
        wins[i].specStep = step;
        wins[i].short = true;
      }
      var w0 = wins[lo];
      if (lastArgE != null && w0 && w0.s > lastArgE) {
        w0.specPreS = lastArgE;
        w0.specPreE = w0.s;
      }
      var n = hi - lo + 1;
      if (n >= 3) {
        wins[hi].specPost = true;
        wins[hi].tail = true;
        if (argE != null && argE > wins[hi].e) {
          wins[hi].e = argE;
          wins[hi].d = wins[hi].e - wins[hi].s;
        }
      } else if (argS != null && n >= 2 && wins[lo + 1].e < (argE != null ? argE : argS)) {
        wins[lo + 1].specPostS = wins[lo + 1].e;
        wins[lo + 1].specPostE = argE != null ? argE : argS;
      }
    }
    function looksSpecRun(lo, hi) {
      var n = hi - lo + 1;
      if (n < 2 || n > MAX_SPEC_WINS || (n % 2) !== 0) return false;
      for (var mi = lo; mi <= hi; mi += 2) {
        var wa = wins[mi], wb = wins[mi + 1];
        // 35B 草稿 = GQA+MoE（fa）；27B 草稿 = GDN+FFN（la）。都按对窗拆步。
        if (!wa || wa.role !== 'attn' || !(wa.fa || wa.la) || (wa.fa && wa.la)) return false;
        if (!wb || wb.role !== 'moe') return false;
      }
      return true;
    }
    function finishQwenChain(argS, argE) {
      var lo = chainWin0, hi = wins.length - 1;
      if (hi < lo) return;
      var n = hi - lo + 1;
      var w0 = wins[lo], w1 = n >= 2 ? wins[lo + 1] : null;
      // 主 ArgMax 之后的短链 = 投机（Gemma→ArgMax 一步；无逐步 ArgMax 的 FA+MoE 对仍按步拆）
      if (afterMain && n <= MAX_SPEC_WINS) {
        if (looksSpecRun(lo, hi)) {
          for (var p = lo; p <= hi; p += 2) {
            specStep++;
            markSpecWins(p, Math.min(p + 1, hi), specStep, null, null);
          }
        } else {
          specStep++;
          markSpecWins(lo, hi, specStep, argS, argE);
        }
        return;
      }
      if (afterMain && n > MAX_SPEC_WINS) {
        afterMain = false;
        sawMain = true;
        closeChainTail();
        return;
      }
      var looksMtp = sawMain && w0 && w0.role === 'attn' && w0.fa && w1 && w1.role === 'moe' && n <= 3;
      if (looksMtp) {
        specStep++;
        markSpecWins(lo, hi, specStep, argS, argE);
      } else if (sawMain && looksSpecRun(lo, hi)) {
        for (var p = lo; p <= hi; p += 2) {
          specStep++;
          markSpecWins(p, Math.min(p + 1, hi), specStep, null, null);
        }
      } else if (sawMain && n >= 2 && (n % 2) === 0 && n <= 4) {
        // 主链之后的短草稿（GDN+FFN 无 FA）不计层，并入本 chunk（无 slot 不另切）
        for (var qi = lo; qi <= hi; qi++) wins[qi].short = true;
      } else {
        if (n >= 4) sawMain = true;
        closeChainTail();
      }
    }
    function onNewChunkPre(s, ri) { // 仅 slot_mapping：下一 Prefill chunk 或 Decode
      if (cur) closeAt(s, ri);
      if (chain) finishQwenChain(null, null);
      chain = false;
      pendingBrk = true;
      // 不复位 afterMain：Index+slot 常在投机之前（下一步 prepare）
    }
    for (var ri = 1; ri < rowN.length; ri++) {
      var nm = rowN[ri];
      if (!nm || isNaN(rowS[ri])) continue;
      var s = rowS[ri], e = s + (rowD[ri] || 0);
      // 层内 aclnnIndex_IndexAiCore_Index 是普通算子（35B 实测上千次），不得断链；
      // 切 chunk 只认 `_compute_slot_mapping_kernel`；连续/断开片段合成一次。
      if (isQwenSlotMapName(nm, sem)) {
        if (!slotMapContinues(s, prevSlot, slotRunE)) onNewChunkPre(s, ri);
        slotRunE = Math.max(slotRunE == null ? e : slotRunE, e);
        prevSlot = true;
        continue;
      }
      prevSlot = false;
      if (isQwenGemmaName(nm, sem)) {          // 链起点（容错：层内出现亦按模块界处理）
        // 连续 Gemma：仍在注意模块则吸收（单独 Gemma 窗 + Gemma+matmul 不当两层）
        if (chain && cur && cur.role === 'attn') {
          if (e > cur.maxE) cur.maxE = e;
          continue;
        }
        var closedMoe = !!(cur && cur.role === 'moe');
        if (cur) closeAt(s, ri);
        // 主模型已走完整 FFN 对后又见 Gemma、且无 slot 硬断 → 投机起
        // （3.6 草稿常在 ArgMax 之前：Gemma 独窗 + Gemma+MatMulV3）
        if (chain && closedMoe && (wins.length - chainWin0) >= 4) {
          finishQwenChain(null, null);
          chain = false;
          if (sawMain && !pendingBrk) afterMain = true;
        }
        // 投机步已闭合（对窗/短 FA 链）后再来 Gemma = 下一步投机或下一主链
        if (afterMain && chain) {
          var hiG = wins.length - 1;
          if (hiG >= chainWin0 && (looksSpecRun(chainWin0, hiG) ||
              (hiG - chainWin0 + 1 <= 4))) {
            finishQwenChain(null, null);
            chain = false;
          }
        }
        if (chain && sawMain && !afterMain) {
          var hiG2 = wins.length - 1;
          if (hiG2 >= chainWin0 && (looksSpecRun(chainWin0, hiG2) ||
              (hiG2 - chainWin0 + 1 <= 3 && wins[chainWin0] && wins[chainWin0].fa))) {
            finishQwenChain(null, null);
            chain = false;
          }
        }
        if (!chain) chainWin0 = wins.length;    // 新链首窗（链内 Gemma 容错不重置）
        chain = true; lastRole = 'attn';
        cur = { s: s, ri: ri, role: 'attn', maxE: e, fa: false, moe: false, la: false, ffn: false, brk: pendingBrk };
        pendingBrk = false;
      } else if (chain && isQwenAnbName(nm, sem)) {  // 模块边界：注意/FFN(MoE)交替
        if (cur) closeAt(s, ri);
        var role = lastRole === 'attn' ? 'moe' : 'attn';
        lastRole = role;
        cur = { s: s, ri: ri, role: role, maxE: e, fa: false, moe: false, la: false, ffn: false, brk: false };
      } else if (chain && isQwenFaName(nm, sem)) {   // FIA → 当前注意模块为 GQA
        if (cur) { cur.fa = true; if (e > cur.maxE) cur.maxE = e; }
      } else if (chain && isMainEndName(nm, sem)) {  // ArgMaxV2 → 断链（主模型止 / 一次投机步止）
        if (cur) { closeAt(s, ri); finishQwenChain(s, e); } // 末模块止于 ArgMax 前；MTP 后再纳入 ArgMax
        if (sawMain) afterMain = true;
        chain = false; pendingBrk = true;
        lastArgE = e;
      } else if (cur) {                              // 模块内普通算子：推进结束时刻
        if (isQwenMoeHintName(nm, sem)) cur.moe = true;
        if (isQwenLaName(nm, sem)) cur.la = true;
        if (isQwenFfnName(nm, sem)) cur.ffn = true;
        if (e > cur.maxE) cur.maxE = e;
      }
    }
    if (cur) { closeAt(cur.maxE, cur.ri); finishQwenChain(null, null); } // 文件末模块兜底
    if (wins.length && wins.every(function (w) { return w.role === 'attn'; })) {
      warnings.push('Qwen 模块边界 AddRmsNormBias 缺失，注意模块未配对 FFN');
    }
    return wins;
  }

  /* ---------- A5-Step 模块链状态机（DSA+FFN / SFA+MoE 对窗） ----------
   * 输入：行名/归零 start/时长表 + 语义常量（文件按时间序；逐行扫描）。
   * 产窗规则（对齐 A5-Step kernel 分层：11×(DSA×3+SFA)+DSA×3 = 47 层）：
   *   链起 = 首个普通 RmsNorm（层 1 Q-norm）或 PP 中段首个 fused；
   *   模块界 = _fused_add_rms_norm_cast_kernel，严格交替 attn / moe（FFN 或 MoE）；
   *   DSA 注意 = FusedInferAttentionScore；SFA 注意 = sparse_attn_prefill / indexer_*；
   *   DSA 后半 = swiglustep（ffn）；SFA 后半 = MoeGatingTopK 等（moe）；
   *   ArgMaxV2 断主模型；chunk 切分仍只认 slot_mapping（连续片段合成一次）。
   *   第 47 层结束后至下一 slot_mapping 的算子并入末模块或留在 chunk 后处理。 */
  function stepChainWindows(rowN, rowS, rowD, sem, warnings) {
    var wins = [];
    var chain = false;
    var cur = null;
    var lastRole = null;
    var pendingBrk = false;
    var prevSlot = false;
    var slotRunE = null;
    function closeAt(endVal, riEnd) {
      if (!cur) return;
      var e = Math.min(cur.maxE, endVal);
      if (e < cur.s) e = cur.s;
      wins.push({ k: wins.length, s: cur.s, e: e, d: e - cur.s, short: false,
                  kind: null, role: cur.role, fa: !!cur.fa, dsa: !!cur.dsa, sfa: !!cur.sfa,
                  moe: !!cur.moe, ffn: !!cur.ffn, brk: !!cur.brk,
                  preIdx: cur.ri, postIdx: riEnd });
      cur = null;
    }
    function startMod(s, ri, e, role, brk) {
      lastRole = role;
      cur = { s: s, ri: ri, role: role, maxE: e, fa: false, dsa: false, sfa: false,
              moe: false, ffn: false, brk: !!brk };
    }
    function onNewChunkPre(s, ri) {
      if (cur) closeAt(s, ri);
      chain = false;
      lastRole = null;
      pendingBrk = true;
    }
    for (var ri = 1; ri < rowN.length; ri++) {
      var nm = rowN[ri];
      if (!nm || isNaN(rowS[ri])) continue;
      var s = rowS[ri], e = s + (rowD[ri] || 0);
      if (isSlotMapName(nm, sem)) {
        if (!slotMapContinues(s, prevSlot, slotRunE)) onNewChunkPre(s, ri);
        slotRunE = Math.max(slotRunE == null ? e : slotRunE, e);
        prevSlot = true;
        continue;
      }
      prevSlot = false;
      if (!chain && (isStepLayerNormName(nm, sem) || isStepFusedName(nm, sem))) {
        chain = true;
        startMod(s, ri, e, 'attn', pendingBrk);
        pendingBrk = false;
      } else if (chain && isStepFusedName(nm, sem)) {
        if (cur) closeAt(s, ri);
        startMod(s, ri, e, lastRole === 'attn' ? 'moe' : 'attn', false);
      } else if (chain && isMainEndName(nm, sem)) {
        if (cur) closeAt(s, ri);
        chain = false;
        lastRole = null;
        pendingBrk = true;
      } else if (cur) {
        if (isStepDsaName(nm, sem)) { cur.dsa = true; cur.fa = true; }
        if (isStepSfaName(nm, sem)) cur.sfa = true;
        if (isStepMoeHintName(nm, sem)) cur.moe = true;
        if (isStepFfnName(nm, sem)) cur.ffn = true;
        if (e > cur.maxE) cur.maxE = e;
      }
    }
    if (cur) closeAt(cur.maxE, cur.ri);
    if (wins.length && wins.every(function (w) { return w.role === 'attn'; })) {
      warnings.push('A5-Step 模块边界 fused_add_rms_norm_cast 缺失，注意模块未配对 FFN/MoE');
    }
    return wins;
  }

  /* ---------- MiniMax-M3 模块链状态机（FA 整层单窗 + SA/MoE 对窗 + 投机单窗） ----------
   * 输入：行名/归零 start/时长表 + 语义常量（文件按时间序；逐行扫描）。
   * 产窗规则（对齐 MiniMax-M3 kernel_details.csv 实测语义，60 层 = 3 FA + 57 SA）：
   *   Gemma 事件流 run = 连续 GemmaRmsNorm 行（仅被非 Gemma 事件行——ANB/SA/MoE/FA
   *   证据、ArgMax——打断；普通行 matmul/通信/rope/Swiglu/Cast 不断）。run 的闭算子
   *   定其义：闭于 FusedInfer → FA 层起点对（输入 norm + q norm，层起点 = run 倒数
   *   第 2 个），开 FA 整层单窗（role='single'）；闭于 SA 证据（MsaIndex 等）→ SA
   *   层内 q/k 对，为注意半层内容不开窗。run 长 ≥3（embedding norm 紧邻 FA1 对）
   *   仅标 FA 窗 brk（窗标记；chunk 一律按 `_compute_slot_mapping_kernel` 切）；
   *   SA 层对窗：attn 半层起 = AddRmsNormBias（FA3 层内残差 ANB 与 SA1 attn 起为
   *     同一物理算子——ANB pend 证据段判别：pend 后续边界前出现 SA 证据 → attn 边界；
   *     FA 层内 ANB#1/#2 由下一 Gemma 对吸收，新 ANB 替换旧 pend）；moe 半层起 =
   *     attn 半层内下一个 ANB（直开，SA 半层内无其它 ANB）；
   *   chunk 尾 = 末 SA moe 后 ANB pend 无 SA/MoE 证据、止于 ArgMaxV2（final norm +
   *     lm_head）→ tail 窗（不计层单位，耗时归后处理）；
   *   ArgMaxV2 = 主采样（首个 = 主模型结束锚点）+ 断链：其后首个普通 RmsNorm
   *     （投机 MTP 层输入 norm，非 Gemma/ANB 族；每投机 chunk 3-5 个）开投机单窗
   *     （short+role='single'，并入本 chunk），止于下一个 ArgMaxV2。防御：
   *     无 fa/sa/moe 证据的投机窗在下一 FA 层起点到达时弃窗，brk 移交新 FA 窗
   *     （实测末个 ArgMax 后无 RmsNorm，正常数据不触发）。 */
  function mm3ChainWindows(rowN, rowS, rowD, sem, warnings) {
    var wins = [];
    var st = 'idle';        // idle | fa | saAttn | saMoe | spec
    var cur = null;         // 当前窗 { s, ri, role, maxE, maxRi, brk, short, fa, moe, sa, tail }
    var gRun = [];          // 事件流连续 GemmaRmsNorm 行号（见上注）
    var pend = null;        // {s, ri} 未决 ANB（SA attn 边界 / chunk 尾 / FA 内吸收）
    var pendingBrk = false; // ArgMax 断链后：投机窗 / 新 FA 窗承接 brk
    var specStep = 0;       // 主 ArgMax 后 RmsNorm→ArgMax 投机步号
    function pushAt(endVal, riEnd) {
      if (!cur) return;
      var e = Math.min(cur.maxE, endVal); // 不越过下一窗起点
      if (e < cur.s) e = cur.s;
      wins.push({ k: wins.length, s: cur.s, e: e, d: e - cur.s, short: !!cur.short,
                  kind: null, role: cur.role, fa: !!cur.fa, moe: !!cur.moe, sa: !!cur.sa,
                  spec: !!cur.spec, specStep: cur.specStep || 0,
                  brk: !!cur.brk, tail: !!cur.tail, preIdx: cur.ri, postIdx: riEnd });
      cur = null;
    }
    function openW(s, ri, role, brk, short) {
      cur = { s: s, ri: ri, role: role, maxE: s + (rowD[ri] || 0), maxRi: ri,
              brk: !!brk, short: !!short, fa: false, moe: false, sa: false, tail: false };
    }
    function advance(e, ri) { // 普通行/内容行推进当前窗结束时刻
      if (cur && e > cur.maxE) { cur.maxE = e; cur.maxRi = ri; }
    }
    /** 封 Gemma run（闭算子 closer：'fa' | 'sa' | 其它事件）：
     *  闭于 FusedInfer（或 fa/idle/spec 态的其它事件——数据缺口防御）→ FA 层起点对，
     *  开 FA 窗（run≥3 = chunk 起点 → brk）；闭于 SA 证据 → SA 层内 q/k 对，不开窗
     *  （其行已作半层内容推进）。 */
    function closeRun(closer) {
      var run = gRun; gRun = [];
      if (run.length < 2) return; // 孤立 Gemma 不成层
      var faStart = closer === 'fa' ||
        (closer !== 'sa' && (st === 'fa' || st === 'idle' || st === 'spec'));
      if (!faStart) return;
      var g0 = run[run.length - 2]; // 输入 norm（run≥3 时倒数第 2 个隔开 embedding norm）
      var faS = rowS[g0];
      if (st === 'spec' && cur && !cur.fa && !cur.sa && !cur.moe) {
        cur = null;          // 无证据投机窗（ArgMax 后预处理误开）→ 弃窗
        pendingBrk = true;   // 其 brk（chunk 断点）移交新 FA 窗
      } else if (cur) {
        pushAt(faS, g0);     // 前窗（FA/SA 半层/投机）止于新 FA 层起点
      }
      var brk = run.length >= 3 || pendingBrk;
      pendingBrk = false;
      pend = null;           // FA 层内 ANB（#1/#2）随层吸收
      st = 'fa';
      openW(faS, g0, 'single', brk, false);
    }
    for (var ri = 1; ri < rowN.length; ri++) {
      var nm = rowN[ri];
      if (!nm || isNaN(rowS[ri])) continue;
      var s = rowS[ri], e = s + (rowD[ri] || 0);
      var isG = isMm3GemmaName(nm, sem);
      var isA = !isG && isMm3AnbName(nm, sem);
      var isSa = !isG && !isA && isMm3SaName(nm, sem);
      var isMoe = !isG && !isA && !isSa && isMm3MoeHintName(nm, sem);
      var isFa = !isG && isMm3FaName(nm, sem);
      var isAmx = !isG && isMainEndName(nm, sem);
      var isRn = !isG && !isA && !isAmx && isGlmNormName(nm, sem); // 普通 RmsNorm（投机层）
      if (isG) {                    // Gemma：run 成员同时是当前窗内容
        gRun.push(ri);
        advance(e, ri);
        continue;
      }
      if (gRun.length && (isA || isSa || isMoe || isFa || isAmx)) {
        closeRun(isFa ? 'fa' : (isSa ? 'sa' : 'x'));
      }
      if (isA) {                    // AddRmsNormBias
        if (st === 'saAttn') {      // attn 半层内唯一下一 ANB = moe 边界 → 直开对窗后半
          pushAt(s, ri);
          openW(s, ri, 'moe', false, false);
          st = 'saMoe';
        } else if (st === 'fa' || st === 'saMoe' || st === 'idle') {
          pend = { s: s, ri: ri };  // 未决（新 ANB 替换旧 pend：FA #1→#2 取近者）
        } else {
          advance(e, ri);           // spec：投机层内 ANB 吸收
        }
      } else if (isSa) {            // SA 证据（split_qkv/MsaIndex/SparseAttentionScore）
        if (pend && st !== 'spec') { // pend = SA attn 边界（含 FA3 层内 ANB#2 同算子）
          if (cur) pushAt(pend.s, pend.ri);
          openW(pend.s, pend.ri, 'attn', false, false);
          pend = null;
          st = 'saAttn';
        } else if (st === 'fa' || st === 'saMoe') { // ANB 缺失防御：就地开 attn 半层
          pushAt(s, ri);
          openW(s, ri, 'attn', false, false);
          st = 'saAttn';
        }
        if (cur) { cur.sa = true; advance(e, ri); }
      } else if (isMoe) {           // MoE 证据（MoeGatingTopK/MegaMoE…）
        if (st === 'saAttn' && !pend) { // ANB 缺失防御：attn 半层内直现 MoE 证据
          pushAt(s, ri);
          openW(s, ri, 'moe', false, false);
          st = 'saMoe';
        } else if (pend && (st === 'fa' || st === 'idle')) { // FA 内 ANB 后直现 MoE 证据
          if (cur) pushAt(pend.s, pend.ri);
          openW(pend.s, pend.ri, 'moe', false, false);
          pend = null;
          st = 'saMoe';
        }
        if (cur) { cur.moe = true; advance(e, ri); }
      } else if (isFa) {            // FusedInferAttentionScore（FA/投机层 GQA 证据）
        if (cur) { cur.fa = true; advance(e, ri); }
      } else if (isAmx) {           // ArgMaxV2：主采样 + 断链
        if (st === 'saMoe' && pend) { // 末 SA moe 后 ANB 止于此 = final norm + lm_head chunk 尾
          pushAt(pend.s, pend.ri);
          wins.push({ k: wins.length, s: pend.s, e: s, d: s - pend.s, short: false,
                      kind: null, role: 'single', fa: false, moe: false, sa: false,
                      brk: false, tail: true, preIdx: pend.ri, postIdx: ri });
          pend = null;
        } else if (cur) {
          pushAt(s, ri);            // 常规收窗（投机窗止于其 ArgMax；缺口防御含 FA/attn）
        }
        pend = null;
        st = 'idle';
        pendingBrk = true;
      } else if (isRn) {            // 普通 RmsNorm
        if (st === 'idle' && pendingBrk) { // ArgMax 后首个 = 投机 MTP 层输入 norm → 投机单窗
          specStep++;
          openW(s, ri, 'single', true, true);
          cur.spec = true;
          cur.specStep = specStep;
          st = 'spec';
        } else {
          advance(e, ri);           // 层内/投机内后续 RmsNorm = 内容
        }
      } else {
        advance(e, ri);             // 普通行（matmul/通信/rope/Swiglu/Cast…）
      }
    }
    if (gRun.length >= 2) closeRun('x');    // 文件末 run 兜底（FA 开窗后由下方封窗）
    if (cur) pushAt(cur.maxE, cur.maxRi);   // 文件末窗兜底（截断卡末层）
    if (!wins.length) {
      warnings.push('MiniMax 模块链未切出层窗（GemmaRmsNorm 对 / AddRmsNormBias 边界序列不完整）');
    }
    return wins;
  }

  /* ---------- DeepSeek（hc 方案）MTP 投机步识别 ----------
   * 实测形态（P-3.5K_1.5K-cc192 pp3 卡）：主模型 chunk → 主 ArgMax（采样/verify）→
   * N×(SWA 注意窗+MoE 窗) 连续投机突发段（同 chunk，窗间仅数 µs）→ verify ArgMax
   * 串（段后 ~0.7ms 起，5-6 个）→ 下一主模型 chunk。步与步之间没有 ArgMax —— 按
   * 「注意窗开新组」分步，不按 ArgMax 分组。主 chunk 判据 = chunk 内含层型证据窗
   * （idx/comp，即 C4A/C128A 层）；投机段的注意窗是纯 SWA（sa 无 idx/comp）不
   * 算主 chunk，且其窗耗时可越过短窗阈值（实测末段 2.4-2.9ms），不能用「含非短
   * 窗」判定。旧数据/fixture 无 Indexer/Compressor 算子 → 无主 chunk，整体跳过。
   * 一步有效判据（与普通采样尾的区分，全部满足才标记）：
   *   ① 组内窗数 ≤3（SWA 草稿层 = 注意窗+MoE 窗，至多再拆一窗）；
   *   ② 组含注意证据（kind='attn' 或 idx/comp/sa）且含 MoE 证据（kind='moe' 或
   *      moeForm）—— 纯 MoE 采样尾（无注意窗）永不满足；
   *   ③ 组由下一注意窗（步界）或 ArgMax 闭合 —— ArgMax 落在窗内部的旧采样窗
   *      不属于任何组，保持原样；区域末尾无 ArgMax 闭合的末组不判（截断安全）；
   *      连续 ArgMax 间的空组跳过（verify+sample 多重采样容错）。
   * 命中 → 组内窗 spec/specStep/short（不计模型层数）；首窗 specPreS/specPreE
   * （上一 ArgMax ~ 本步起点 = 前处理，仅 ArgMax 后首组设），末窗 specPostS/
   * specPostE（末窗末 ~ 闭合 ArgMax 末 = verify/采样，仅 ArgMax 闭组设）。步号
   * 按主 chunk 重置（12 次 decode × 3 步 → 步号恒 1..3，mtpN=3=投机深度）；其后
   * parse 的 chunk 级兜底（全 spec chunk）把含步 chunk 标 sampling/mtp 供 UI 分组。无投机
   * 的 profile 天然无候选区，不受影响。 */
  function hcCloseSpecGroup(st, group, arg, openE, openFromArg) { // hcSpecSteps 内部：闭合判定+标记
    if (!group.length) return;          // 空组：连续 ArgMax（多重采样）间无窗 → 跳过
    if (group.length > 3) return;       // 窗数过多 → 普通采样突发段，保持原样
    var hasAttn = false, hasMoe = false;
    for (var g = 0; g < group.length; g++) {
      var gw = group[g];
      if (gw.kind === 'attn' || gw.idx || gw.comp || gw.sa) hasAttn = true;
      if (gw.kind === 'moe' || gw.moeForm) hasMoe = true;
    }
    if (!hasAttn || !hasMoe) return;    // 证据不全（纯 MoE 采样尾等）→ 保持原样
    st.step++;
    var w0 = group[0], wL = group[group.length - 1];
    for (var i = 0; i < group.length; i++) {
      group[i].spec = true;
      group[i].specStep = st.step;
      group[i].short = true;
    }
    if (openFromArg && w0.s > openE) { w0.specPreS = openE; w0.specPreE = w0.s; }
    if (arg && arg.e > wL.e) { wL.specPostS = wL.e; wL.specPostE = arg.e; }
  }
  function hcSpecSteps(wins, passes, args) {
    if (!args || !args.length) return;
    var mainPi = []; // 主 chunk（含 idx/comp 层型证据窗）下标；纯 SWA+MoE 投机突发段不算
    for (var pi = 0; pi < passes.length; pi++) {
      for (var wl = passes[pi].winLo; wl <= passes[pi].winHi; wl++) {
        if (wins[wl].idx || wins[wl].comp) { mainPi.push(pi); break; }
      }
    }
    for (var mi = 0; mi < mainPi.length; mi++) {
      var p = passes[mainPi[mi]];
      var lastMainE = -Infinity;
      for (var wl2 = p.winLo; wl2 <= p.winHi; wl2++) {
        if ((wins[wl2].idx || wins[wl2].comp) && wins[wl2].e > lastMainE) lastMainE = wins[wl2].e;
      }
      if (lastMainE === -Infinity) {
        for (var wl3 = p.winLo; wl3 <= p.winHi; wl3++) {
          if (!wins[wl3].spec && !wins[wl3].short && wins[wl3].e > lastMainE) lastMainE = wins[wl3].e;
        }
      }
      if (lastMainE === -Infinity) continue;
      var argLo = -1; // 主 ArgMax = 末窗结束后的首个 ArgMax；无 → 本 chunk 后无投机区（PP 前缀卡）
      for (var ai = 0; ai < args.length; ai++) {
        if (args[ai].s >= lastMainE) { argLo = ai; break; }
      }
      if (argLo < 0) continue;
      var mainArg = args[argLo];
      var nextMainS = (mi + 1 < mainPi.length) ? wins[passes[mainPi[mi + 1]].winLo].s : Infinity;
      var rArgs = []; // 区域 ArgMax（主 ArgMax 后、下一主 chunk 首窗前；均已时间序）
      for (var aj = argLo + 1; aj < args.length && args[aj].s < nextMainS; aj++) rArgs.push(args[aj]);
      var rWins = []; // 区域窗（主 ArgMax 结束后才起的窗；与主 ArgMax 重叠的保守不取）
      for (var wj = 0; wj < wins.length; wj++) {
        if (wins[wj].s > mainArg.e && wins[wj].s < nextMainS) rWins.push(wins[wj]);
      }
      // 归并扫描：ArgMax 完全在窗前 → 闭组；ArgMax 落窗内 → 该窗弃（旧采样尾）；
      // 注意窗且当前组非空 → 步界闭组（无后处理段）后开新组
      var st = { step: 0 }, group = [], openE = mainArg.e, openFromArg = true, rai = 0;
      for (var ri = 0; ri < rWins.length; ri++) {
        var w = rWins[ri];
        while (rai < rArgs.length && rArgs[rai].e <= w.s) {
          hcCloseSpecGroup(st, group, rArgs[rai], openE, openFromArg);
          group = [];
          openE = rArgs[rai].e;
          openFromArg = true;
          rai++;
        }
        if (rai < rArgs.length && rArgs[rai].s < w.e) continue; // ArgMax 在窗内部 → 弃
        var wAttn = !!(w.kind === 'attn' || w.idx || w.comp || w.sa);
        if (wAttn && group.length) { // 新注意窗 = 下一投机步：闭当前组（步界闭组）
          hcCloseSpecGroup(st, group, null, openE, openFromArg);
          openE = group[group.length - 1].e;
          openFromArg = false;
          group = [];
        }
        group.push(w);
      }
      while (rai < rArgs.length) { // 尾随 verify ArgMax：首个闭末组，其余空组跳过
        hcCloseSpecGroup(st, group, rArgs[rai], openE, openFromArg);
        group = [];
        openE = rArgs[rai].e;
        openFromArg = true;
        rai++;
      }
    }
  }

  /* ---------- 主入口 ----------
   * parse(rows2d, headerMap, sem, opts)
   *   rows2d 由 csv.parseCsvText 产出（rows2d[0] = 表头行）
   *   opts.exactTime 保留开关（未来可开）；opts.nameIntern 字符串驻留表（可选）
   * 返回：
   * {
   *   map, rows,                 // 表头映射与原始行引用（详情抽屉用）
   *   nKernels, minStart,        // 有效行数、文件最小 start（归零基准, µs）
   *   windows: [{ k, s, e, d, short, kind, role, preIdx, postIdx }], // 时间序；s/e/d 已归零；
   *                                                             // role: GLM 方案 'single'/'attn'/'moe'，Hc 方案 null
   *                                                             // hc 方案另置层型证据 idx/comp/sa 与 MoE 形态 moeForm
   *   passes:  [{ k, s, e, d, nWin, nShort, winLo, winHi, phase }], // chunk；winLo..winHi 为 windows 下标；
   *                                                             // phase: 'prefill'|'decode'|null（算子名证据，phaseHints 可配）
   *   markers: { cast: [{s}], argMaxExact: [{s}], argMaxAll: [{s}], hcPreStart: [{s,e}] },
   *   unpairedPre / unpairedPost, mode, warnings
   *   scheme: 'hc'|'qwen'|'glm'|null,  // 命中的分层方案（HcPre/HcPost > Qwen 模块链 > GLM A3 层链 > GLM A2 算子链）
   *   probe: { hc, gemma, norm, anb, qbm3, tail, anbPair }  // 方案标记普查（Name 子串命中行数；anbPair=相邻双 ANB 计数）
   * }
   * mode: 'layered' 有层窗 / 'noMarkers' 无任何 HcPre/HcPost
   */
  function parse(rows, map, sem, opts) {
    opts = opts || {};
    var warnings = [];
    var intern = opts.nameIntern || null;
    var nameKey = 'name', startKey = 'start', durKey = 'dur';

    var minStart = Infinity;
    var rowS = new Array(rows.length);   // 每行归零后 start；无 start 行 = NaN
    var rowD = new Array(rows.length);   // 每行 duration
    var rowN = new Array(rows.length);   // 驻留 name（null = 无）
    var rowSh = new Array(rows.length);  // Input Shapes 原文（无列 = ''）
    var hasShapes = map.has && map.has('shapes');

    for (var ri = 1; ri < rows.length; ri++) {
      var row = rows[ri];
      if (!row) { rowS[ri] = NaN; rowSh[ri] = ''; continue; }
      var nm = map.getTrim(row, nameKey);
      rowN[ri] = nm ? (intern ? intern(nm) : nm) : null;
      var s = csv.num(map.get(row, startKey));
      rowS[ri] = (s === null) ? NaN : s;
      if (s !== null && s < minStart) minStart = s;
      rowD[ri] = csv.num(map.get(row, durKey));
      rowSh[ri] = hasShapes ? (map.get(row, 'shapes') || '') : '';
    }
    var nKernels = 0, nWithTime = 0;
    for (var ri2 = 1; ri2 < rows.length; ri2++) {
      if (rowN[ri2] === null) continue;
      nKernels++;
      if (!isNaN(rowS[ri2])) nWithTime++;
    }
    if (!isFinite(minStart)) minStart = 0;
    for (var ri3 = 1; ri3 < rows.length; ri3++) {
      if (!isNaN(rowS[ri3])) rowS[ri3] -= minStart;
    }

    // --- 事件扫描（层标记 + Cast/ArgMax；三方案：HcPre/HcPost、GLM 算子链、Qwen 模块链）---
    /* 事件种类 k：1=HcPre 2=HcPost 3=Cast 4=ArgMaxV2(精确) 5=ArgMax(子串)
     *   6=GLM Slice 7=GLM RmsNorm 8=AddRmsNormBias(GLM/Qwen 共用) 9=GLM QuantBatchMatmulV3
     *   10=GLM MatmulCommon_MatMulV2 11=GLM MoE 提示算子 12=Qwen GemmaRmsNorm
     *   13=hc 前处理锚 aclnnIndex_IndexAiCore_Index（markers.hc.preStart）
     *   14=GLM AddRmsNorm FFN 起（非 Bias） 15=GLM QuantMatmul（FFN 后半）
     *   16=_compute_slot_mapping_kernel（Index 后的跨族 chunk 起点） */
    var evs = []; // {ri, s, k}
    var nHc = 0, nGlmNorm = 0, nGlmAddNorm = 0, nGlmTail = 0, nGemma = 0, nQwenAnb = 0, nQbm3 = 0, nMm3Sa = 0, nQwenLa = 0;
    var nStepFused = 0, nStepSfa = 0, nStepRope = 0;
    for (var ri4 = 1; ri4 < rows.length; ri4++) {
      var nm4 = rowN[ri4];
      if (!nm4) continue;
      var s4 = rowS[ri4];
      if (isNaN(s4)) continue;
      var k4 = 0;
      if (isLayerStartName(nm4, sem)) k4 = 1;
      else if (isLayerEndName(nm4, sem)) k4 = 2;
      else if (isMainStartName(nm4, sem)) k4 = 3;
      else if (isMainEndName(nm4, sem)) k4 = 4;
      else if (isAnyArgMaxName(nm4, sem)) k4 = 5;
      else if (isGlmSliceName(nm4, sem)) k4 = 6;
      else if (isQwenGemmaName(nm4, sem)) { k4 = 12; nGemma++; } // 须先于 k=7（GemmaRmsNorm 含 RmsNorm 子串）
      else if (isGlmNormName(nm4, sem)) { k4 = 7; nGlmNorm++; }
      else if (isGlmAddNormName(nm4, sem) || isQwenAnbName(nm4, sem)) {
        k4 = 8; nGlmAddNorm++;
        if (isQwenAnbName(nm4, sem)) nQwenAnb++;
      }
      else if (isGlmFfnNormName(nm4, sem)) k4 = 14; // DSA+FFN 半层界（须后于 Bias）
      else if (isGlmQbm3Name(nm4, sem)) { k4 = 9; nQbm3++; }
      else if (isGlmMm2Name(nm4, sem)) { k4 = 10; nGlmTail++; }
      else if (isGlmMoeHintName(nm4, sem)) k4 = 11;
      else if (isGlmFfnHintName(nm4, sem)) k4 = 15;
      else if (isSlotMapName(nm4, sem)) k4 = 16;
      else if (isHcPreStartName(nm4, sem)) k4 = 13; // hc/GLM5.2 前处理锚
      if (isMm3SaName(nm4, sem)) nMm3Sa++; // MiniMax SA 证据（独立于 k 分类，mm3 机器自扫描行）
      if (isQwenLaName(nm4, sem)) nQwenLa++; // GDN 线性注意：有则优先 Qwen，避免 27B 投机 mrope 误入 mm3
      if (isStepFusedName(nm4, sem)) nStepFused++;
      if (isStepSfaName(nm4, sem)) nStepSfa++;
      if (isStepRopeName(nm4, sem)) nStepRope++;
      if (k4 === 1 || k4 === 2) nHc++;
      if (k4) evs.push({ ri: ri4, s: s4, k: k4 });
    }
    evs.sort(function (a, b) { return a.s - b.s || a.k - b.k; });

    /* 方案选择：有 HcPre/HcPost → DeepSeek 工具链 LIFO 配对；
     * 否则 fused_add_rms_norm_cast + rope/SFA 证据 → A5-Step 模块链（无 Gemma/ANB，
     *   优先于 MiniMax/Qwen/GLM，避免首层 RmsNorm 误入 GLM）；
     * 否则 GemmaRmsNorm+AddRmsNormBias+SA 证据齐 → MiniMax 模块链（优先于 Qwen ——
     *   两工具链同用 GemmaRmsNorm/AddRmsNormBias，mm3 以 SA 证据算子区分）；
     * 否则 GemmaRmsNorm+AddRmsNormBias 齐 → Qwen 模块链（优先于 GLM ——
     *   GLM 尾算子 MatmulCommon_MatMulV2 为通用算子，不能单独定性）；
     * 否则 GLM 链完整 → A3 双 ANB 层链（两个 AddRmsNormBias 之间无 RmsNorm，
     *   实测每层 2 个 ANB）优先于 A2 算子链（RmsNorm + ANB + 尾算子）；
     * 均无 → noMarkers 退化。 */
    var useHc = nHc > 0;
    var useStep = !useHc && nStepFused > 0 && (nStepSfa > 0 || nStepRope > 0);
    var useMm3 = !useHc && !useStep && nGemma > 0 && nQwenAnb > 0 && nMm3Sa > 0 && nQwenLa === 0;
    var useQwen = !useHc && !useStep && !useMm3 && nGemma > 0 && nQwenAnb > 0;
    // A3 判别：k8(ANB) 后未见 k7(RmsNorm) 又现 k8 = 双 ANB 层（A2 每层仅 1 个 ANB）；
    // GLM5.2 DSA+FFN 的 AddRmsNorm（k=14）亦作半层界，计入 anbOpen
    var nAnbPair = 0, anbOpen = false;
    for (var pi2 = 0; pi2 < evs.length; pi2++) {
      var kk = evs[pi2].k;
      if (kk === 7) anbOpen = false;
      else if (kk === 8 || kk === 14) { if (anbOpen) nAnbPair++; anbOpen = true; }
    }
    var useGlmA3 = !useHc && !useStep && !useMm3 && !useQwen && nGlmNorm > 0 && nGlmAddNorm > 0 && nAnbPair > 0;
    var useGlm = !useHc && !useStep && !useMm3 && !useQwen && !useGlmA3 && nGlmNorm > 0 && nGlmAddNorm > 0 && nGlmTail > 0;
    // 方案标记 + 普查（诊断用：noMarkers 时自报缺哪类标记；diag.js 同源复用）
    var scheme = useHc ? 'hc' : (useStep ? 'step' : (useMm3 ? 'mm3' : (useQwen ? 'qwen' : ((useGlmA3 || useGlm) ? 'glm' : null))));
    var probe = { hc: nHc, gemma: nGemma, norm: nGlmNorm, anb: nGlmAddNorm, qbm3: nQbm3, tail: nGlmTail, anbPair: nAnbPair, mm3Sa: nMm3Sa, qwenLa: nQwenLa,
                  stepFused: nStepFused, stepSfa: nStepSfa, stepRope: nStepRope };

    var wins = [];
    var stack = []; // LIFO：兼容嵌套与串行两种形态；串行时等价 FIFO
    var unpairedPre = [], unpairedPost = [];
    var cast = [], argMaxExact = [], argMaxAll = [], hcPreStart = [], slotMap = [];
    for (var ei = 0; ei < evs.length; ei++) {
      var ev = evs[ei];
      var mEnd = ev.s + (rowD[ev.ri] || 0); // 结束 = Start + Duration
      if (ev.k === 3) cast.push({ s: ev.s, e: mEnd, ri: ev.ri });
      else if (ev.k === 4) { argMaxExact.push({ s: ev.s, e: mEnd, ri: ev.ri }); argMaxAll.push({ s: ev.s, e: mEnd, ri: ev.ri }); }
      else if (ev.k === 5) argMaxAll.push({ s: ev.s, e: mEnd, ri: ev.ri });
      else if (ev.k === 13) hcPreStart.push({ s: ev.s, e: mEnd, ri: ev.ri });
      else if (ev.k === 16) {
        var smLast = slotMap.length ? slotMap[slotMap.length - 1] : null;
        var prevEv = ei > 0 ? evs[ei - 1] : null;
        if (smLast && ((prevEv && prevEv.k === 16) || ev.s <= smLast.e + SLOT_FRAG_SLACK)) {
          smLast.e = Math.max(smLast.e, mEnd);
        } else {
          slotMap.push({ s: ev.s, e: mEnd, ri: ev.ri });
        }
      }
      else if (useHc) {
        if (ev.k === 1) { stack.push(ev); continue; }
        if (ev.k === 2) {
          if (!stack.length) { unpairedPost.push(ev); continue; }
          var pre = stack.pop();
          var d = mEnd - pre.s;
          wins.push({ k: wins.length, s: pre.s, e: mEnd,
                      d: d, short: false, kind: null, role: null, preIdx: pre.ri, postIdx: ev.ri });
        }
      }
    }
    if (useHc && stack.length) unpairedPre = stack;

    // --- GLM 算子链状态机（A3 双 ANB 层链 / A2 Dense 单窗 + DSA+MoE 对窗）---
    if (useGlmA3) wins = glmA3ChainWindows(evs, rowS, rowD, warnings);
    else if (useGlm) wins = glmChainWindows(evs, rowS, rowD, warnings);

    // --- Qwen 模块链状态机（注意+FFN 对窗；ArgMax 断链/投机）---
    if (useQwen) wins = qwenChainWindows(rowN, rowS, rowD, sem, warnings);

    // --- A5-Step 模块链状态机（DSA+FFN / SFA+MoE 对窗）---
    if (useStep) wins = stepChainWindows(rowN, rowS, rowD, sem, warnings);

    // --- MiniMax 模块链状态机（FA 单窗 + SA/MoE 对窗 + 投机单窗）---
    if (useMm3) wins = mm3ChainWindows(rowN, rowS, rowD, sem, warnings);

    var mode = wins.length ? 'layered' : 'noMarkers';
    if (wins.length) {
      if (useHc && (unpairedPre.length || unpairedPost.length)) {
        warnings.push('HcPre/HcPost 配对不完整：未配 pre=' + unpairedPre.length +
                      '，未配 post=' + unpairedPost.length);
      }
    } else {
      // 退化自诊断：普查命中标记 + 指明差哪条链（见 noMarkersWarnings）
      warnings.push.apply(warnings, noMarkersWarnings(probe, scheme));
    }

    if (!argMaxExact.length && argMaxAll.length) {
      warnings.push('未命中精确 ArgMaxV2 名称，按 ArgMax 子串回退（主模型结束定位或受影响）');
    }

    // --- 层窗类型提示（抽样扫描窗内行，最多 400 行/窗）---
    for (var wi = 0; wi < wins.length; wi++) {
      var w = wins[wi];
      var hints = {};
      var scanned = 0;
      // hc 方案：窗内层型/MoE 形态证据（DeepSeek-V4 结构识别；旧数据无该类算子时
      // 字段缺席/为假，下游行为不变。抽样同 400 行上限——均窗 ~33 行远未触顶）
      var hEv = (scheme === 'hc')
        ? { idx: false, comp: false, sa: false, mega: false, unp: false, dfc: false, disp: false, comb: false }
        : null;
      var gEv = (scheme === 'glm')
        ? { dsa: false, sfa: false, ffn: false, moe: false, mega: false, unp: false, dfc: false, disp: false, comb: false }
        : null;
      var sEv = (scheme === 'step')
        ? { dsa: false, sfa: false, ffn: false, moe: false, mega: false, unp: false, dfc: false, disp: false, comb: false }
        : null;
      // 行号区间 [preIdx, postIdx] 的行即窗内容（文件按时间序时精确）
      var lo = Math.min(w.preIdx, w.postIdx), hi = Math.max(w.preIdx, w.postIdx);
      for (var rj = lo + 1; rj < hi && scanned < 400; rj++) {
        var n5 = rowN[rj];
        if (!n5) continue;
        hints[n5] = (hints[n5] || 0) + 1;
        if (hEv) {
          if (isHcIndexerName(n5, sem)) hEv.idx = true;
          if (isHcCompressorName(n5, sem)) hEv.comp = true;
          if (isHcSparseAttnName(n5, sem)) hEv.sa = true;
          hcMoeFormEv(n5, hEv, sem);
        }
        if (gEv) {
          if (isGlmIndexerName(n5, sem)) gEv.dsa = true;
          if (isGlmSfaName(n5, sem)) gEv.sfa = true;
          if (isGlmFfnHintName(n5, sem)) gEv.ffn = true;
          if (isGlmMoeHintName(n5, sem)) gEv.moe = true;
          glmMoeFormEv(n5, gEv, sem);
        }
        if (sEv) {
          if (isStepDsaName(n5, sem)) sEv.dsa = true;
          if (isStepSfaName(n5, sem)) sEv.sfa = true;
          if (isStepFfnName(n5, sem)) sEv.ffn = true;
          if (isStepMoeHintName(n5, sem)) sEv.moe = true;
          stepMoeFormEv(n5, sEv, sem);
        }
        scanned++;
      }
      w.kind = windowKindHint(hints);
      // GLM/Qwen 方案窗：算子名无提示时按 role 定阶段（attn/moe）
      if (!w.kind && (w.role === 'attn' || w.role === 'moe')) w.kind = w.role;
      if (hEv) {
        // 层型证据（dataset.hcStructureCheck 按层型序校验：Indexer→C4A/Compressor→C128A）
        w.idx = hEv.idx; w.comp = hEv.comp; w.sa = hEv.sa;
        // MoE 实测形态（窗级优先级：MegaMoE 全融合 > MoeTokenUnpermute >
        // DispatchFFNCombine > Dispatch+Combine 两算子同窗 = MC2 未启用）
        w.moeForm = hEv.mega ? 'MegaMoE' : hEv.unp ? 'MoeTokenUnpermute'
          : hEv.dfc ? 'DispatchFFNCombine' : (hEv.disp && hEv.comb) ? 'Dispatch+Combine' : null;
        // kind 补强：全局 KIND_HINTS 未命中时按 hc 证据定阶段（裸 Dispatch/Combine
        // 子串对全局表过宽不入表，仅此处受控使用；不覆盖已有判定）
        if (!w.kind) {
          if (w.moeForm) w.kind = 'moe';
          else if (hEv.idx || hEv.comp || hEv.sa) w.kind = 'attn';
        }
      }
      if (gEv) {
        w.dsa = gEv.dsa;
        w.sfa = gEv.sfa;
        if (gEv.ffn) w.ffn = true;
        if (gEv.moe) w.moe = true;
        w.moeForm = gEv.mega ? 'MegaMoE' : gEv.unp ? 'MoeTokenUnpermute'
          : gEv.dfc ? 'DispatchFFNCombine' : (gEv.disp && gEv.comb) ? 'Dispatch+Combine' : (w.moeForm || null);
        if (!w.kind) {
          if (w.moeForm || gEv.moe || (w.ffn && w.role === 'moe')) w.kind = 'moe';
          else if (gEv.dsa || gEv.sfa) w.kind = 'attn';
        }
      }
      if (sEv) {
        w.dsa = !!(w.dsa || sEv.dsa);
        w.sfa = !!(w.sfa || sEv.sfa);
        if (sEv.ffn) w.ffn = true;
        if (sEv.moe) w.moe = true;
        if (sEv.dsa) w.fa = true;
        w.moeForm = sEv.mega ? 'MegaMoE' : sEv.unp ? 'MoeTokenUnpermute'
          : sEv.dfc ? 'DispatchFFNCombine' : (sEv.disp && sEv.comb) ? 'Dispatch+Combine' : (w.moeForm || null);
        if (!w.kind) {
          if (w.moeForm || sEv.moe || (w.ffn && w.role === 'moe')) w.kind = 'moe';
          else if (sEv.dsa || sEv.sfa) w.kind = 'attn';
        }
      }
    }

    // --- chunk（处理片）切分 ---
    var passes = [];
    if (wins.length) {
      wins.sort(function (a, b) { return a.s - b.s || a.k - b.k; });
      // 重新编号
      for (var wi2 = 0; wi2 < wins.length; wi2++) wins[wi2].k = wi2;
      var slotCuts = collectChunkCuts(rowN, rowS, sem, rowD);
      applyChunkCutBreaks(wins, slotCuts);
      // 切 chunk 只认 `_compute_slot_mapping_kernel`（跳过已标投机的窗，硬断落在其后首个主模型窗）。
      // ArgMax 断链 / 层间大间隙不再切开：无该算子 → 整段同一 chunk；投机并入本 chunk。
      // PP 不靠切分，而靠「相邻两次 slot_mapping 之间层数 < 整模型」推断（如 12/48 → PP4）。
      var slotBrkAt = {};
      if (wins.length && slotCuts.length) {
        var w0s = wins[0].s;
        for (var sc = 0; sc < slotCuts.length; sc++) {
          if (slotCuts[sc] <= w0s) continue;
          for (var sw = 1; sw < wins.length; sw++) {
            if (wins[sw].s >= slotCuts[sc] && !wins[sw].spec) { slotBrkAt[sw] = true; break; }
          }
        }
      }
      var gaps = [];
      for (var gi = 1; gi < wins.length; gi++) gaps.push(wins[gi].s - wins[gi - 1].e);
      gaps.sort(function (a, b) { return a - b; });
      var sp = sem.splitProfile || {};
      var T = 0;
      if (gaps.length) {
        T = Math.max(pct(gaps, 0.9) * (sp.K1 != null ? sp.K1 : 2.5),
                     pct(gaps, 0.5) + (sp.K2 != null ? sp.K2 : 100));
      }
      // 短窗阈值：文件级众数窗耗时（仅 Hc 方案无 role 窗 —— GLM/Qwen 模块窗
      // 耗时天然悬殊（GDN≪FFN），误剔会破坏对窗配对，采样/投机由 chunk 级兜底）
      var durs = wins.map(function (w) { return w.d; });
      var modalDur = median(durs);
      var frac = (sp.shortWindowFrac != null) ? sp.shortWindowFrac : 0.3;
      for (var wj = 0; wj < wins.length; wj++) {
        if (!wins[wj].role && wins[wj].d < modalDur * frac) wins[wj].short = true;
      }
      // 切 chunk：仅 slot_mapping 打上的 slotBrkAt（不再用窗 brk / 间隙 T）
      var cur = { k: 0, winLo: 0, winHi: -1, s: wins[0].s, e: wins[0].e };
      for (var wk = 0; wk < wins.length; wk++) {
        if (wk > 0 && slotBrkAt[wk]) {
          cur.winHi = wk - 1;
          finalizePass(cur, wins);
          passes.push(cur);
          cur = { k: passes.length, winLo: wk, winHi: -1, s: wins[wk].s, e: wins[wk].e,
                  brkStart: true };
        }
        cur.e = Math.max(cur.e, wins[wk].e);
      }
      cur.winHi = wins.length - 1;
      finalizePass(cur, wins);
      passes.push(cur);

      // --- chunk 边界佐证：间隙区内无 Cast/Index/slot_mapping 的切分并回前一 chunk ---
      // 同一文件混含 prefill/decode chunk 时，decode chunk 内窗间间隙可达 prefill 的 5-7×，
      // T 被占多数的 prefill 间隙标定过低 → decode chunk 被切碎。合法 chunk 起点 =
      // Cast 或 Index 后的 _compute_slot_mapping_kernel。仅限 GLM（Hc 采样突发段独立
      // 校准不得合并）。标记 < 2 或不足 chunk 数一半不启用。
      var nStartMk = cast.length + hcPreStart.length + slotMap.length;
      if (scheme === 'glm' && nStartMk >= 2 && nStartMk * 2 >= passes.length && passes.length > 1) {
        function markInGap(arr, lo, hi) {
          for (var gi2 = 0; gi2 < arr.length; gi2++) {
            if (arr[gi2].s >= lo && arr[gi2].s <= hi) return true;
          }
          return false;
        }
        var merged = [passes[0]];
        for (var mi = 1; mi < passes.length; mi++) {
          var prevP = merged[merged.length - 1], nxtP = passes[mi];
          if (nxtP.brkStart) { merged.push(nxtP); continue; }
          var gzLo = wins[prevP.winHi].e, gzHi = wins[nxtP.winLo].s;
          var hit = markInGap(cast, gzLo, gzHi) || markInGap(hcPreStart, gzLo, gzHi) ||
                    markInGap(slotMap, gzLo, gzHi);
          if (hit) merged.push(nxtP);
          else {
            prevP.winHi = nxtP.winHi;
            prevP.e = Math.max(prevP.e, nxtP.e);
            finalizePass(prevP, wins);
          }
        }
        for (var ri3 = 0; ri3 < merged.length; ri3++) merged[ri3].k = ri3;
        passes = merged;
      }

      // DeepSeek-V4（hc）MTP：主 ArgMax 后 SWA+MoE 短窗组逐步标记 spec
      if (scheme === 'hc') hcSpecSteps(wins, passes, argMaxExact.length ? argMaxExact : argMaxAll);
      // 全局补标：主 ArgMax 后短尾 / 下一 chunk 短头（Qwen GDN、GLM A2、MiniMax 等）
      markSpecByArgMax(wins, passes, argMaxExact.length ? argMaxExact : argMaxAll);
      peelLeadingSpecPasses(wins, passes);

      // chunk 级两分类（兜底）：chunk 总耗时 < 中位 chunk 总耗时×samplingPassFrac → 整个 chunk 为采样/投机 chunk
      // （cc192 pp3：12 chunk ≈100-160ms vs 12 采样 chunk ≈3-4ms；个别采样窗时长可越过窗级短窗
      //   阈值混入，chunk 级判定修正——采样 chunk 所有窗一律 short，不贡献模型层数）。
      // Decode 主模型耗时 ≪ Prefill，但层窗数与 Prefill 同量级 → 不得当采样。
      var totals = passes.map(function (p) { return p.d; });
      totals.sort(function (a, b) { return a - b; });
      var medTotal = pct(totals, 0.5);
      var pFrac = (sp.samplingPassFrac != null) ? sp.samplingPassFrac : 0.5;
      var maxNWin = 0;
      for (var pn = 0; pn < passes.length; pn++) {
        if (passes[pn].nWin > maxNWin) maxNWin = passes[pn].nWin;
      }
      for (var pi = 0; pi < passes.length; pi++) {
        if (passes[pi].d < medTotal * pFrac) {
          if (maxNWin >= 8 && passes[pi].nWin * 2 >= maxNWin) continue;
          passes[pi].sampling = true;
          for (var wl = passes[pi].winLo; wl <= passes[pi].winHi; wl++) wins[wl].short = true;
        }
      }

      // MiniMax chunk 级两分类：投机 chunk 为单短窗（mm3 状态机 short 标记），其 chunk 总耗时即投机
      // 耗时 —— decode 文件投机 chunk 可占多数（实测 87/116），中位 chunk 总耗时被拉到投机量级，
      // 上方时长阈值失效；改按「chunk 内全部窗均 short」判定（主 chunk 60 层窗 + tail 恒非全短）。
      if (scheme === 'mm3') {
        for (var piM = 0; piM < passes.length; piM++) {
          if (passes[piM].sampling) continue;
          var allShort = true;
          for (var wlM = passes[piM].winLo; wlM <= passes[piM].winHi; wlM++) {
            if (!wins[wlM].short) { allShort = false; break; }
          }
          if (allShort) passes[piM].sampling = true;
        }
      }

      // 全方案：整个 chunk 窗均 spec → 强制采样 chunk，并透出步号供 UI 分组。
      if (scheme === 'qwen' || scheme === 'hc' || scheme === 'glm' || scheme === 'mm3' || scheme === 'step') {
        for (var piQ = 0; piQ < passes.length; piQ++) {
          var nSpec = 0, nAll = 0, stepQ = 0;
          for (var wlQ = passes[piQ].winLo; wlQ <= passes[piQ].winHi; wlQ++) {
            nAll++;
            if (wins[wlQ].spec) { nSpec++; stepQ = wins[wlQ].specStep || stepQ; }
          }
          if (nAll && nSpec === nAll) {
            passes[piQ].sampling = true;
            passes[piQ].mtp = true;
            passes[piQ].specStep = stepQ;
            for (var wlQs = passes[piQ].winLo; wlQs <= passes[piQ].winHi; wlQs++) {
              wins[wlQs].short = true;
            }
          }
        }
      }

      // Prefill/Decode 含主模型 + 投机：全 spec 的 MTP chunk 并回上一主 chunk。
      // 切界只靠 slot_mapping（及间隙/Cast 合并），不把投机单独成组。
      passes = absorbSpecPasses(wins, passes);

      // --- chunk 相位（Prefill/Decode）：算子名证据 + Input Shapes 首维 + 时长兜底 ---
      // prefill 证据（如 GDN 分块扫描 Chunk*）优先于 decode：vLLM chunked prefill
      // 迭代可同时携带 decode token（Chunk*+Recurrent* 并存，实测归 Prefill）；
      // 仅 decode 证据（Recurrent*）→ decode；两者皆无 → 形状/时长兜底。
      // 相位算子只扫主模型段（投机窗可能含 Indexer/SFA，不能把 Decode 标成 Prefill）。
      // Input Shapes 序列维大 → 锁 Prefill（时长不得因某一个异常偏长的 Prefill
      //   把其余大 shape chunk 改成 Decode）；序列维很小 → Decode。
      // 时长只填尚未标注的 chunk，且用中位数抗异常长尾。
      var ph = sem.phaseHints || {};
      var preK = ph.prefill || [], decK = ph.decode || [];
      for (var ppi = 0; ppi < passes.length; ppi++) {
        var span = mainSpanOfPass(passes[ppi], wins);
        passes[ppi].phase = (preK.length || decK.length) ?
          phaseOfPass(span, rowN, rowS, preK, decK) : null;
      }
      refinePhaseByShape(passes, rowS, rowSh, wins, sp.decodeShapeDimMax);
      refinePhaseByDuration(passes, sp.phaseDurRatio, sp.decodeShapeDimMax);
      ensurePhase(passes); // 主模型 chunk 必标 Prefill/Decode（现有+未来模型同一规则）
    }

    var repeatMatch = null;
    var layerRepeat = g.PA && g.PA.layerRepeat;
    if (!layerRepeat && typeof require === 'function') {
      try { layerRepeat = require('./layer-repeat.js'); } catch (eLR) { layerRepeat = null; }
    }
    var repeatCut = false;
    if (layerRepeat && nKernels >= 80) {
      var timedLR = [];
      for (var lri = 1; lri < rowN.length; lri++) {
        if (!rowN[lri] || isNaN(rowS[lri])) continue;
        var durLR = rowD[lri] || 0;
        timedLR.push({ name: rowN[lri], s: rowS[lri], e: rowS[lri] + durLR });
      }
      timedLR.sort(function (a, b) { return a.s - b.s; });
      try { repeatMatch = layerRepeat.analyze(timedLR); } catch (eAn) { repeatMatch = null; }
    }
    // 层界仍是标记窗。这里只记下重复算子切分，供标记方案对不上模型时再用。
    if (repeatMatch && repeatMatch.cuts && repeatMatch.cuts.length) {
      var c0 = repeatMatch.cuts[0];
      var cN = repeatMatch.cuts[repeatMatch.cuts.length - 1];
      var phCut = (sem && sem.phaseHints) || {};
      var preCut = phCut.prefill || [], decCut = phCut.decode || [];
      var spanCut = { s: c0.s, e: cN.e };
      repeatMatch.phase = (preCut.length || decCut.length)
        ? phaseOfPass(spanCut, rowN, rowS, preCut, decCut) : null;
      if (!repeatMatch.phase) repeatMatch.phase = 'prefill';
    }

    return {
      map: map, rows: rows,
      nKernels: nKernels, nWithTime: nWithTime, minStart: minStart,
      windows: wins, passes: passes,
      markers: { cast: cast, argMaxExact: argMaxExact, argMaxAll: argMaxAll, hcPreStart: hcPreStart, slotMap: slotMap },
      unpairedPre: unpairedPre.length, unpairedPost: unpairedPost.length,
      mode: mode, scheme: scheme, probe: probe, warnings: warnings,
      repeatMatch: repeatMatch, repeatCut: repeatCut
    };
  }

  function finalizePass(p, wins) {
    var nShort = 0, total = 0;
    for (var i = p.winLo; i <= p.winHi; i++) {
      total++;
      if (wins[i].short) nShort++;
    }
    p.nWin = total;
    p.nShort = nShort;
    p.sampling = false;
    p.d = p.e - p.s;
  }

  /** chunk 是否整段投机窗（MTP 草稿，不计模型层） */
  function passAllSpec(wins, p) {
    if (!p || p.winLo == null || p.winHi < p.winLo) return false;
    var n = 0, nSpec = 0;
    for (var i = p.winLo; i <= p.winHi; i++) {
      n++;
      if (wins[i] && wins[i].spec) nSpec++;
    }
    return n > 0 && nSpec === n;
  }

  /** 全 spec 的 MTP chunk 并入上一主模型 chunk：Prefill/Decode = 主模型+投机，
   *  切界靠 slot_mapping，不把投机单独成组。 */
  function absorbSpecPasses(wins, passes) {
    if (!passes || passes.length < 2) return passes;
    var out = [passes[0]];
    for (var i = 1; i < passes.length; i++) {
      var p = passes[i];
      var prev = out[out.length - 1];
      var specOnly = !!(p && (p.mtp || passAllSpec(wins, p)));
      var prevMain = prev && !prev.mtp && !passAllSpec(wins, prev);
      if (specOnly && prevMain) {
        prev.winHi = p.winHi;
        prev.e = Math.max(prev.e, p.e);
        finalizePass(prev, wins);
        prev.sampling = false;
        prev.mtp = false;
        prev.specStep = undefined;
      } else {
        out.push(p);
      }
    }
    for (var k = 0; k < out.length; k++) out[k].k = k;
    return out;
  }

  /** 主模型时间域：投机窗之前。相位/形状判定只用这段，避免 MTP 的 Indexer/SFA
   *  把 Decode 标成 Prefill；chunk 总耗时仍含投机（Prefill ≫ Decode）。 */
  function mainSpanOfPass(p, wins) {
    var e = p.e;
    if (wins && p.winLo != null) {
      for (var i = p.winLo; i <= p.winHi; i++) {
        if (wins[i] && wins[i].spec) { e = wins[i].s; break; }
      }
    }
    return { s: p.s, e: e };
  }

  /** chunk 相位判定：chunk 时间域 [p.s, p.e] 内算子名证据计数 —— prefill 证据（GDN 分块
   *  扫描 Chunk* 等）命中 → 'prefill'（chunked prefill 迭代可混 decode 算子，取
   *  prefill 优先）；否则 decode 证据（Recurrent* 等）→ 'decode'；皆无 → null。 */
  function phaseOfPass(p, rowN, rowS, preK, decK) {
    var nPre = 0, nDec = 0;
    for (var ri = 1; ri < rowN.length; ri++) {
      var s = rowS[ri];
      if (isNaN(s) || s < p.s || s > p.e) continue;
      var nm = rowN[ri];
      if (!nm) continue;
      for (var a = 0; a < preK.length; a++) {
        if (nm.indexOf(preK[a]) >= 0) { nPre++; break; }
      }
      for (var b = 0; b < decK.length; b++) {
        if (nm.indexOf(decK[b]) >= 0) { nDec++; break; }
      }
    }
    return nPre > 0 ? 'prefill' : (nDec > 0 ? 'decode' : null);
  }

  /** Decode 前处理+主模型+投机明显短于「典型」Prefill：只填尚未标注的 chunk。
   *  用中位数抗异常长尾（某一个 Prefill 卡住变很长时，其余大耗时差不得改成 Decode）。
   *  Input Shapes 序列维已经很大的 chunk 锁 Prefill，时长不得覆盖。 */
  function refinePhaseByDuration(passes, ratio, maxDec) {
    ratio = ratio != null ? ratio : 5;
    maxDec = maxDec != null ? maxDec : 16;
    var idxs = [];
    var durs = [];
    for (var i = 0; i < passes.length; i++) {
      if (!passes[i].sampling && !passes[i].mtp) { idxs.push(i); durs.push(passes[i].d); }
    }
    if (idxs.length < 2) return;
    var medD = median(durs);
    if (!(medD > 0)) return;
    var lock = maxDec * 4;
    for (var k = 0; k < idxs.length; k++) {
      var p = passes[idxs[k]];
      if (p.shapeMed != null && p.shapeMed > lock) {
        if (!p.phase) p.phase = 'prefill';
        continue;
      }
      if (p.phase) continue;
      if (p.d < medD / ratio) p.phase = 'decode';
      else p.phase = 'prefill';
    }
  }

  /** 主模型 chunk 必须落到 Prefill 或 Decode。算子/形状/时长之后仍未标的：
   *  相对中位时长明显更短 → Decode；其余默认 Prefill。不覆盖已有相位。采样/MTP 不标。 */
  function ensurePhase(passes, ratio) {
    ratio = ratio != null ? ratio : 1.5;
    var idxs = [];
    var durs = [];
    for (var i = 0; i < passes.length; i++) {
      if (!passes[i].sampling && !passes[i].mtp) { idxs.push(i); durs.push(passes[i].d); }
    }
    if (!idxs.length) return;
    var medD = median(durs);
    if (idxs.length >= 2 && medD > 0) {
      for (var k = 0; k < idxs.length; k++) {
        var p = passes[idxs[k]];
        if (p.phase) continue;
        p.phase = p.d < medD / ratio ? 'decode' : 'prefill';
      }
    }
    for (var m = 0; m < idxs.length; m++) {
      if (!passes[idxs[m]].phase) passes[idxs[m]].phase = 'prefill';
    }
  }

  /** Input Shapes 第一维（token 维）。`2048,128` / `(1, 4096)` / `1` → 数字。 */
  function firstShapeDim(sh) {
    if (sh == null || sh === '') return null;
    var m = String(sh).match(/(\d+)/);
    if (!m) return null;
    var n = +m[1];
    return isFinite(n) && n > 0 ? n : null;
  }
  /** 各操作数第一维的最大值（`1,128;2048,64` → 2048）。Decode 常是 batch/token=1 在前，
   *  Prefill 的序列维会出现在另一个操作数的第一维。 */
  function tokenShapeDim(sh) {
    if (sh == null || sh === '') return null;
    var parts = String(sh).split(/[;|]/);
    var best = null;
    for (var i = 0; i < parts.length; i++) {
      var d = firstShapeDim(parts[i]);
      if (d != null && (best == null || d > best)) best = d;
    }
    return best;
  }

  /** Decode 算子 Input Shapes 序列维通常很小。中位数 ≤ maxDec → decode；
   *  明显大于 maxDec → 锁 prefill（时长不得再改）。同文件大/小维差 ≥8× 时短侧 decode。 */
  function refinePhaseByShape(passes, rowS, rowSh, wins, maxDec) {
    maxDec = maxDec != null ? maxDec : 16;
    if (!rowSh || !rowS) return;
    var idxs = [], meds = [];
    for (var i = 0; i < passes.length; i++) {
      if (passes[i].sampling || passes[i].mtp) continue;
      var span = mainSpanOfPass(passes[i], wins);
      var dims = [];
      for (var ri = 1; ri < rowSh.length; ri++) {
        var s = rowS[ri];
        if (isNaN(s) || s < span.s || s > span.e) continue;
        var d = tokenShapeDim(rowSh[ri]);
        if (d != null) dims.push(d);
      }
      if (!dims.length) continue;
      idxs.push(i);
      meds.push(median(dims));
    }
    if (!idxs.length) return;
    var maxM = 0, minM = Infinity;
    for (var j = 0; j < meds.length; j++) {
      if (meds[j] > maxM) maxM = meds[j];
      if (meds[j] < minM) minM = meds[j];
    }
    var split = idxs.length >= 2 && minM > 0 && maxM >= Math.max(maxDec * 4, minM * 8);
    var lock = maxDec * 4;
    for (var k = 0; k < idxs.length; k++) {
      var p = passes[idxs[k]];
      p.shapeMed = meds[k];
      if (meds[k] > lock) p.phase = 'prefill';
      else if (meds[k] <= maxDec) p.phase = 'decode';
      else if (split && meds[k] < Math.sqrt(maxM * minM)) p.phase = 'decode';
      else if (split && !p.phase) p.phase = 'prefill';
    }
  }

  return {
    parse: parse,
    isLayerStartName: isLayerStartName,
    isLayerEndName: isLayerEndName,
    isMainStartName: isMainStartName,
    isMainEndName: isMainEndName,
    isAnyArgMaxName: isAnyArgMaxName,
    isGlmSliceName: isGlmSliceName,
    isGlmNormName: isGlmNormName,
    isGlmAddNormName: isGlmAddNormName,
    isGlmQbm3Name: isGlmQbm3Name,
    isGlmMm2Name: isGlmMm2Name,
    isGlmMoeHintName: isGlmMoeHintName,
    isGlmFfnNormName: isGlmFfnNormName,
    isGlmFfnHintName: isGlmFfnHintName,
    isGlmIndexerName: isGlmIndexerName,
    isGlmSfaName: isGlmSfaName,
    isQwenGemmaName: isQwenGemmaName,
    isQwenAnbName: isQwenAnbName,
    isQwenFaName: isQwenFaName,
    isQwenLaName: isQwenLaName,
    isQwenFfnName: isQwenFfnName,
    isQwenMoeHintName: isQwenMoeHintName,
    isQwenSlotMapName: isQwenSlotMapName,
    isSlotMapName: isSlotMapName,
    isMm3SaName: isMm3SaName,
    isStepFusedName: isStepFusedName,
    isStepLayerNormName: isStepLayerNormName,
    isStepRopeName: isStepRopeName,
    isStepDsaName: isStepDsaName,
    isStepSfaName: isStepSfaName,
    isStepFfnName: isStepFfnName,
    isStepMoeHintName: isStepMoeHintName,
    isHcPreStartName: isHcPreStartName,
    isHcIndexerName: isHcIndexerName,
    isHcCompressorName: isHcCompressorName,
    isHcSparseAttnName: isHcSparseAttnName,
    isHcMoeHintName: isHcMoeHintName,
    windowKindHint: windowKindHint,
    phaseOfPass: phaseOfPass,
    refinePhaseByDuration: refinePhaseByDuration,
    refinePhaseByShape: refinePhaseByShape,
    ensurePhase: ensurePhase,
    firstShapeDim: firstShapeDim,
    tokenShapeDim: tokenShapeDim,
    absorbSpecPasses: absorbSpecPasses,
    markSpecByArgMax: markSpecByArgMax,
    KIND_HINTS: KIND_HINTS,
    pct: pct, median: median
  };
});
