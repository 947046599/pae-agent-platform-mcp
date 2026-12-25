/* dataset.js — 数据集语义组装：形态判定、模型匹配、跨 pp 级层重建（纯函数）
 *
 * 输入：各 rank/整模型的 seg.parse 结果 + 目录信息 + PA_MODELS
 * 输出：DatasetRecord（纯 JSON 结构，无函数、无原始行——可直接序列化入 IndexedDB）
 *
 * 窗→层规则（阶段0 校准，probe-report.md 结论段）：
 *   - 模型层（结构单元）= 注意力半层窗 + MoE 半层窗 = 2 个 HcPre..HcPost 窗（pair 形态）；
 *     兼容整模型单文件里每层仅 1 窗（single 形态，层内同时含 attn+moe 算子）。
 *   - 分卡 run：每 stage 的 chunk 按序号 k 跨卡对齐（stage 文件内剔除采样 chunk），
 *     第 k chunk 全模型层窗总数 Σ_s == 模型层数 → exact；恒定但不等 → unknown(实测 N)；
 *     随 k 漂移 / 层窗奇偶破坏 → weak（放弃整模型重建，仅逐卡逐 chunk 视图）。
 *   - 层区间按「连续切分假设」分配全局层号：stage0 起 1..n1、stage1 n1+1..n1+n2 …
 *   - 采样/投机 chunk（seg.passes[].sampling）不贡献模型层；整模型形态下 primary 主采样
 *     锚点之后、下一主模型 chunk 之前的每个 ArgMax = 1 次投机推理（多 chunk 不跨 chunk 累计）。
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.dataset = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  /** 组装引擎版本戳：解析/组装语义升级（如 Qwen 模型尾窗剔除、chunk 相位）时 +1。
   *  记录在导入时刻由当时的引擎组装并固化进 IndexedDB——旧记录不会自动重组装，
   *  打开时按 _ver 比对，不符则用缓存 CSV 重解析迁移（main.js migrateRecord）。
   *  1 = 无版本戳时代（尾窗/相位修复前，35B 会组出 41 单位/未知模型）；
   *  2 = Qwen 模型尾窗 tail 剔除 + chunk 相位 phase + 版本戳引入；
   *  3 = GLM A3 双 ANB 层链识别（此前 A3 工具链 GLM 数据退化 noMarkers）+
   *      退化 whole 记录 schema 补全（passes/layerRefs/markers/primaryIdx）；
   *  4 = PP 前缀分片模型识别（单卡 whole 实测层数 = 整模型前 ceil(layers/s) 层
   *      且形态/链族吻合 → 命中整模型，此前一律 unknown）；
   *  5 = chunk 相位证据扩充（phaseHints 补 GLM/DeepSeek 实测 prefill 算子：
   *      SparseFlashAttention/SparseAttnSharedkv/LightningIndexer——此前仅 Qwen
   *      算子，GLM/DeepSeek chunk 全部无相位）；
   *  6 = MiniMax-M3 模块链（mm3 方案）接入 + 模型匹配链族门控（MiniMax-M3 与
   *      Qwen3.5-397B 同为 60 层 MoE，run/whole 两路按 seg.scheme 隔离，此前跨族
   *      误报）+ 投机计数上界（多 chunk 文件 specCount 只数到下一主模型 chunk 起点）；
   *  7 = Qwen3.5-35B MTP 投机步（主链后短链 FA+MoE：GemmaRmsNorm → FIA →
   *      AddRmsNormBias 为 attention/MoE 界 → 下一 ANB 至 ArgMax 为本步后处理，
   *      ArgMax 至下一 Gemma 为下一步前处理；窗/chunk 打 spec/mtp，不计主模型层）；
   *  8 = Qwen3.5-27B 结构口径：前处理 = Cast~GemmaRmsNorm；层序校验 12×(LA×3+FA×1)；
   *      后处理 = 链末 AddRmsNormBias~ArgMax（tail 窗起）；LA 窗打 la（ChunkGateDelta/Conv1D）；
   *  9 = DeepSeek-V4 结构口径：hc 前处理 = IndexAiCore_Index~首窗 HcPre（缺则回退
   *      Cast，合法版本差异不告警）；层型证据校验（Indexer→C4A/Compressor→C128A，
   *      仅告警不降级匹配）；MoE 实测形态识别（4 形态，Dispatch+Combine = MC2 未
   *      启用）；hc MTP 投机步（主 ArgMax 后 SWA+MoE 小窗组逐 ArgMax 闭合标记
   *      spec，不计层数）；
      *  10 = GLM5.2 结构口径：78 层全对窗 3×(DSA+FFN)+18×(SFA×3+DSA)+SFA×3 与
   *      GLM5.1（3 单窗 Dense+75 对窗）互斥；AddRmsNorm（非 Bias）FFN 半层界；
   *      层型证据 Indexer→DSA / 仅 SFA→SFA（周期校验）；前处理 Index~首 RmsNorm；
   *      ArgMax 后模糊 MTP；MoE 形态同 hc；
   *  11 = GLM5.1/5.2 互斥收紧：LightningIndex 模糊命中（含 LightningIndexer）；
   *      5.1 混合形态亦走 DSA/SFA 周期（SFA 无 Indexer → 拒 5.1）；5.2 允许前
   *      leadingSingles 层 FFN 未切开仍为单窗；
   *  12 = GLM5.2 主 ArgMax 后 MTP 硬断 chunk（brk+spec），不并入下一 chunk（否则
   *      78+投机步=81 层导致整模型未识别）；下一 chunk 以 Cast/Index 或 DSA+FFN 起；
   *  13 = GLM5.2 MTP 收紧：ArgMax 后仅 MoE 层标投机；无 MoE 的 DSA+FFN 单窗亦为
   *      下一主 chunk；匹配允许剥掉首/尾 1..8 层 MoE 投机残留（81→78）；
   *  14 = Qwen3.5-27B 结构口径：前处理 Index~Gemma（缺则 Cast）；chunk 起点 =
   *      Index 后 _compute_slot_mapping_kernel；投机 FA+FFN（GQA/QuantMatmul/
   *      split_qkv_rmsnorm_mrope）不并入下一 chunk；
   *  15 = 跨族 chunk 起点：Index 后 _compute_slot_mapping_kernel 对随后首窗打 brk
   *      （GLM/Qwen/hc/mm3 共用）；GLM 不再用 Cast 结束 MTP（Cast 夹在 ArgMax 与
   *      投机之间会把 MTP 并进下一 chunk，81 层无法识别）；
   *  16 = Prefill 投机粘连：Index+slot 在 MTP 之前时保持 afterMain，投机标 spec 后
   *      再硬断主 chunk（否则 78+3=81）；Qwen GDN 优先于 MiniMax（mrope ≠ rope），
   *      避免 27B 被 mm3 切成约 61 层未知。
   *  17 = Qwen3.5-35B：10×(3×(GDN+MoE)+1×(GQA+MoE))=40 层；slot_mapping 单独即切
   *      下一 Prefill chunk / Decode；Decode 层窗数同 Prefill 不得当采样；Prefill/
   *      Decode = 算子名 + 时长（Decode 明显短于 Prefill）；GQA = FusedInferAttentionScore
   *      （Prefill/Decode 同算子）；
   *  18 = Prefill/Decode 含主模型+投机，全 spec 的 MTP 并入上一主 chunk；
   *  19 = chunk 只按 `_compute_slot_mapping_kernel` 切开（无该算子则同一 chunk；
   *      层间间隙/ArgMax 不再切）；相邻两次之间层数不足整模型才判 PP
   *      （如 27B 48 层、slot 间 12 层 → PP4）。
   *  20 = 切分规则升为全局不变量（现有+未来模型）；主模型 chunk 必标 Prefill/Decode
   *      并画方块（无算子/形状证据时按时长或默认 Prefill）；
   *  21 = Qwen 链内 `IndexAiCore_Index` 不再断链（35B 层内上千次 Index 会把每个
   *      chunk 掐成 1 窗）；切 chunk 只认 slot_mapping。LA 证据补 CausalConv1d /
   *      fused_gdn_gating / recompute_w_u_fwd。
   *  22 = 连续 `_compute_slot_mapping_kernel`（算子被断开成多段）合成一次切点。
   *  23 = 主 ArgMax 后投机按 Gemma→ArgMax 收一步（步内多 Gemma 不当新层）；
   *      投机不得污染下一主 chunk 层数；前缀层符合结构即可大胆标模型。
   *  24 = Prefill/Decode：Input Shapes 序列维大则锁 Prefill，时长不得因某一个
   *      异常偏长的 Prefill 把其余大 shape chunk 改成 Decode。
   *  25 = 投机规则覆盖所有模型（Qwen GDN+FFN / GLM A2 / MiniMax 与 35B/A3/hc
   *      同一口径：主 ArgMax 后至下一步 ArgMax 为一步，不得并入前后 chunk 层数）。
   *  26 = 模型库加入 Qwen3.6-27B（16×(LA×3+FA×1)=64 层 Dense，与 3.5-27B 同结构）。
   *  27 = Qwen3.6-27B 与 3.5 同一套投机规则；chunk 前/后缀符合结构即可大胆标模型
   *      （对窗残层最多剥 16，不再卡在 6 层导致 64+MTP 未识别）。
   *  28 = 主链完整 FFN 后再见 GemmaRmsNorm（ArgMax 尚未到）视为投机起；连续 Gemma
   *      并入同一注意窗（单独 Gemma 窗 + Gemma+MatMulV3 窗不再拆成层）。
   *  29 = 模型库加入 A5-Step（11×(DSA×3+SFA)+DSA×3 = 47 层）；step 模块链
   *      （首层 RmsNorm + fused_add_rms_norm_cast 交替注意/FFN·MoE）；前处理 =
   *      slot_mapping ~ 首个 RmsNorm；后处理 = 末层至下一 slot_mapping。
   *  30 = 重复出现的算子先切层，再按结构路径对单层（融合算子外层 profile 与 inner
   *      两条路都算同一步）。层数对不上模型库、但路径对上时，按其中一次前向标注。
   *  31 = 这条切分命中时，层界直接用它，不再用标记窗。标记切分只在没有切分结果时保留。
   *  32 = 标记切层优先。标记窗对上模型（含同一 chunk 内整段重复）时保持原层界；
   *      只有标记方案对不上模型库时，才改用重复算子的层界。 */
  var ENGINE_VER = 32;

  /** rankKey 与解析结果的紧凑封装（由调用方扫描产出） */
  function normRank(rank) {
    // rank: { key, dir, dp,pp,tp,dcp,ep,rn, seg } 或 { key, dir, seg, err }
    if (!rank.seg) rank.mode = 'error';
    return rank;
  }

  /** 取一 chunk 内「模型窗」（非采样 chunk、非短窗、非模型尾窗、非 MTP 投机窗）。
   *  tail 窗 = Qwen 链末奇数模块（主模型 final norm + lm_head，seg 置标记）——
   *  不算层结构，耗时归后处理（buildWhole postUs 用同口径末窗）。
   *  spec 窗 = 主模型止后的 FA+MoE 投机步，不计层。 */
  function modelWindowsOfPass(seg, pass) {
    var out = [];
    for (var i = pass.winLo; i <= pass.winHi; i++) {
      var w = seg.windows[i];
      if (!w.short && !w.tail && !w.spec) out.push(w);
    }
    return out;
  }

  /** MTP 投机步汇总（Qwen FA+MoE / hc SWA+MoE 通用）：按 specStep 聚合前处理 /
   *  FA(注意) / MoE / 后处理耗时。注意/ MoE 归因：Qwen 按 role+fa/moe 窗标记；
   *  hc 窗无 role → 按 kind（seg 层型证据补强产出）归因。 */
  function specStepsOf(seg) {
    var by = {}, order = [];
    var ws = (seg && seg.windows) || [];
    for (var i = 0; i < ws.length; i++) {
      var w = ws[i];
      if (!w.spec || !w.specStep) continue;
      var st = by[w.specStep];
      if (!st) {
        st = by[w.specStep] = { step: w.specStep, preUs: 0, faUs: 0, moeUs: 0, postUs: 0 };
        order.push(st);
      }
      if (w.specPreS != null && w.specPreE != null) {
        st.preUs = Math.max(0, w.specPreE - w.specPreS);
      }
      if (w.specPost) st.postUs = w.d;
      else if (w.specPostS != null && w.specPostE != null) {
        st.postUs = Math.max(0, w.specPostE - w.specPostS);
      }
      if (w.role === 'attn' && !w.specPost) st.faUs = w.d;
      else if (w.role === 'single' && (w.fa || w.la) && !w.specPost) st.faUs = w.d;
      else if (w.role === 'moe') st.moeUs = w.d;
      else if (!w.role && w.kind === 'attn' && !w.specPost) st.faUs = w.d; // hc SWA 注意窗
      else if (!w.role && w.kind === 'moe') st.moeUs = w.d;                // hc MoE 窗
    }
    return order;
  }

  /** chunk 内模型窗 → 层单位。带 role 的窗（GLM/Qwen 方案）：'single' 独立成层，
   *  'attn'+'moe' 相邻配对成层，孤窗降级单窗层；无 role（Hc 方案）走奇偶
   *  交替校验：pair 形态 2 窗/层；single 形态 1 窗/层。
   *  返回 { units: [{ kind:'pair', w0, w1 } | { kind:'single', w0 }], nPair, nWin, altOk } */
  function unitsOfWindows(ws) {
    var units = [];
    var n = ws.length;
    if (ws.some(function (w) { return w.role; })) {
      // GLM 形态感知路径：role 逐窗定形（Dense 单窗层 + DSA+MoE 对窗层可混排）
      for (var i = 0; i < n; i++) {
        var w = ws[i];
        if (w.role === 'attn') {
          var nxt = i + 1 < n ? ws[i + 1] : null;
          if (nxt && nxt.role === 'moe') { units.push({ kind: 'pair', w0: w, w1: nxt }); i++; }
          else units.push({ kind: 'single', w0: w }); // MoE 半层缺失/被剔 → 孤立注意窗
        } else {
          // 'single'（Dense 整层）或孤立 'moe' → 单窗层
          units.push({ kind: 'single', w0: w });
        }
      }
      var nPairR = units.filter(function (u) { return u.kind === 'pair'; }).length;
      return { units: units, nPair: nPairR, nWin: n, pairForm: nPairR > 0 };
    }
    // 交替校验（pair 形态前提）：相邻窗 kind 应 (attn|moe|?)(moe|attn|?) 相异或未知
    var allPair = n % 2 === 0;
    var alt = true;
    for (var i2 = 0; i2 + 1 < n && allPair; i2 += 2) {
      var a = ws[i2].kind, b = ws[i2 + 1].kind;
      if (a && b && a === b) { alt = false; break; }
    }
    var pairForm = allPair && (alt || ws.every(function (w) { return !w.kind; }));
    if (pairForm) {
      for (var j = 0; j + 1 < n; j += 2) {
        units.push({ kind: 'pair', w0: ws[j], w1: ws[j + 1] });
      }
    } else {
      for (var k = 0; k < n; k++) units.push({ kind: 'single', w0: ws[k] });
    }
    return { units: units, nPair: pairForm ? units.length : 0, nWin: n, pairForm: pairForm };
  }

  /** 模型匹配（整模型一个 chunk 或 run 的第 k chunk Σ）
   *  - matchModel(count, models, ffnForm)：仅按层数（run 路径 / 兼容旧调用）；
   *    ffnForm='moe'|'dense'（run 路径按各 stage 对窗 w1 的 MoE 证据多数表决）可
   *    跳过后半模块形态矛盾的模型（48 层 Qwen3.5-27B Dense vs 122B MoE）；
   *  - matchModel(units, models)：数组形态 → 层数 + 单位形态双重校验（whole 路径）。
   *    声明了 _unitKinds 的模型须形态吻合：GLM5.1 = 3 单窗 Dense + 75 对窗 DSA
   *    （混合形态逐位置校验）；Qwen3.5 系列 = 全对窗（unitForm:'pair'，实测须全
   *    对窗）且 denseFFN/moeFFN 模型按对窗 w1 的 MoE 证据算子多数表决（27B Dense
   *    FFN vs 35B/122B/397B MoE；27B 与 122B 同为 48 层，正靠此区分）。
   *    未声明形态的模型（DeepSeek 系列）仅按层数命中（兼容整模型单窗/对窗两种实测形态）；
   *  - matchModel(units, models, ffnForm, { scheme, sem })：整模型未命中且给了
   *    seg 方案 → PP 前缀分片回退（ppPrefixMatch，单卡 whole 开 PP 场景）。
   *    命中时 layers 返回整模型层数并附 ppPrefix: { stage, layers, total }。
   *    opts.noPpPrefix：run 多卡路径禁止该回退（缺卡 = 不完整 run，不是单卡分片）。 */
  function matchModel(unitCount, models, ffnForm, opts) {
    opts = opts || {};
    var units = null;
    if (Array.isArray(unitCount)) { units = unitCount; unitCount = units.length; }
    for (var i = 0; i < models.length; i++) {
      var m = models[i];
      if (m.layers !== unitCount) continue;
      if (opts.scheme && m.chain && m.chain !== opts.scheme) continue; // 链族门控（count/units 两路；MiniMax-M3 与 Qwen3.5-397B 同为 60 层 MoE，仅凭层数+形态会跨族误报）
      if (ffnForm === 'moe' && m.denseFFN) continue;   // 实测 MoE 证据过半 → 排除 Dense 模型
      if (ffnForm === 'dense' && m.moeFFN) continue;   // 实测无 MoE 证据 → 排除 MoE 模型
      if (units && !formMatches(m, units)) continue;
      return { model: m, layers: unitCount };
    }
    // 整模型层数多 1..16：MTP 投机层并入本 chunk 时剥掉头/尾再配。
    // 有结构声明的模型：前/后精确 layers 位形态吻合即可大胆命中（投机识别不准时
    // 仍按前缀标模型）；无结构声明的（DeepSeek）仍要求剥掉段像 MTP。
    if (units) {
      var stripped = matchMtpStrip(units, models, ffnForm, opts);
      if (stripped) return stripped;
    }
    // 整模型未命中 → PP 前缀分片回退（仅数组形态 = whole 路径，且需 seg 方案做链族门控）
    if (units && opts.scheme && !opts.noPpPrefix) {
      var pp = ppPrefixMatch(units, models, ffnForm, opts);
      if (pp) return pp;
    }
    return { model: null, layers: unitCount };
  }
  /** 投机残留层：已打 spec，或同时有 Indexer + MoE（MTP = Indexer+SFA+MoE）。
   *  DSA+FFN 无 MoE、SFA 无 Indexer 都不剥，避免把 5.2 末 3 层 SFA+MoE 当 MTP。 */
  function looksLikeMtpUnit(u) {
    if (!u) return false;
    if ((u.w0 && u.w0.spec) || (u.w1 && u.w1.spec)) return true;
    var moe = (u.w1 && u.w1.moe) || (u.w0 && u.w0.moe);
    return !!(moe && u.w0 && u.w0.dsa);
  }
  /** 有层型/单位形态声明 → 前缀吻合即可大胆标模型（不依赖投机窗是否打上 spec）。 */
  function hasStructGate(m) {
    if (m._unitKinds) return true;
    var exp = m._expanded;
    if (!exp) return false;
    for (var t = 1; t <= exp.layers; t++) {
      var ty = exp[t] && exp[t].type;
      if (ty === 'LA' || ty === 'FA' || ty === 'DSA' || ty === 'SFA') return true;
    }
    return false;
  }
  function looksLikeSpecExtra(u) {
    if (looksLikeMtpUnit(u)) return true;
    if (!u) return false;
    if (u.w0 && (u.w0.spec || u.w0.short) && (u.w1 || u.kind === 'single')) return true;
    // 未打 spec 时：Qwen GQA/GDN 对窗、DeepSeek SWA、GLM DSA 草稿
    if (u.w0 && u.w0.fa && u.w1 && (u.w1.moe || u.w1.ffn || u.kind === 'pair')) return true;
    if (u.w0 && u.w0.la && u.w1) return true;
    if (u.kind === 'single' && u.w0 && u.w0.role === 'attn') return true;
    return !!(u.w0 && (u.w0.sa || u.w0.dsa) && u.w1);
  }
  function leftoverOk(xs, extra, maxBold, maxExtra, bold) {
    if (!xs.length) return true;
    if (xs.every(looksLikeSpecExtra)) return true;
    // 裸单窗（无投机证据）不剥：否则 47 对+1 单会误贴 A5-Step（或 35B）。
    // 有结构的模型：残层是对窗（投机未打 spec 时常如此）且层数不多 → 前/后缀吻合即可大胆标。
    if (!bold) return false;
    if (xs.some(function (u) { return u && u.kind === 'single' && !looksLikeSpecExtra(u); })) return false;
    if (extra <= maxBold) return true;
    return extra <= maxExtra && xs.every(function (u) { return u && u.kind === 'pair'; });
  }
  function matchMtpStrip(units, models, ffnForm, opts) {
    var maxExtra = 16;
    var maxBold = 6; // 无投机形态、且残层不是整齐对窗时最多按前缀剥这么多层
    var best = null;
    for (var i = 0; i < models.length; i++) {
      var m = models[i];
      var extra = units.length - m.layers;
      if (extra < 1 || extra > maxExtra) continue;
      if (opts.scheme && m.chain && m.chain !== opts.scheme) continue;
      if (ffnForm === 'moe' && m.denseFFN) continue;
      if (ffnForm === 'dense' && m.moeFFN) continue;
      var bold = hasStructGate(m);
      var head = units.slice(0, m.layers);
      var suf = units.slice(m.layers);
      if (formMatches(m, head) && leftoverOk(suf, extra, maxBold, maxExtra, bold)) {
        var recT = { model: m, layers: m.layers, skipTail: extra };
        if (!best || extra < best.extra || (extra === best.extra && m.layers > best.rec.layers)) {
          best = { extra: extra, rec: recT };
        }
        continue;
      }
      var pre = units.slice(0, extra);
      var rest = units.slice(extra);
      if (formMatches(m, rest) && leftoverOk(pre, extra, maxBold, maxExtra, bold)) {
        var recH = { model: m, layers: m.layers, skipHead: extra };
        if (!best || extra < best.extra || (extra === best.extra && m.layers > best.rec.layers)) {
          best = { extra: extra, rec: recH };
        }
      }
    }
    return best ? best.rec : null;
  }
  /** PP 前缀/末段分片匹配（matchModel 整模型未命中后的回退；单卡 whole 开 PP 场景）：
   *  单卡 profiling 只含一个 stage 的层。首 stage（pp0）= 整模型前缀：实测
   *  L ∈ [floor(layers/s)-slack, ceil(layers/s)+slack]（覆盖均分 / 首段多一层两种
   *  切分 + 按层型配载的不均切分——MiniMax-M3 PP2 = 28+32 ≠ 30+30，slack 取
   *  splitProfile.ppSlack）且单位形态与模型前 L 层一致 → 命中整模型；
   *  末 stage（卡内含 ArgMax＝采样头所在）= 整模型后缀：形态与模型末 L 层一致 →
   *  命中并标记 tail（形态声明的模型方可区分前后缀）。
   *  候选择优：同一 L 可落多个 (模型, 级数) 容差区（20 层同时在 DeepSeek-Pro 的
   *  61/3 与 Flash 的 43/2 区内）→ 取 |L − layers/s| 最贴近均分者；同偏差保序，
   *  后缀候选先入列（末段卡优先尾形态）。
   *  链族门控：模型声明 chain 时须与 seg.scheme 同族（DeepSeek=hc / GLM=glm /
   *  Qwen=qwen / MiniMax=mm3 / A5-Step=step）——仅靠层数会跨族误报。中段 stage 不做猜测（无
   *  ArgMax 时只试前缀；全对窗中段与前缀形态不可区分）。返回
   *  { model, layers: 整模型层数, ppPrefix: { stage, layers, total, tail? } } 或 null。 */
  function ppPrefixMatch(units, models, ffnForm, opts) {
    var L = units.length;
    if (L <= 0) return null;
    var sp = (opts.sem && opts.sem.splitProfile) || {};
    var stages = sp.ppStages || [2, 3, 4, 6, 8, 16];
    var slack = sp.ppSlack != null ? sp.ppSlack : 2;
    var best = null; // { dev, model, s, tail }
    function offer(m, s, tail) {
      var dev = Math.abs(L - m.layers / s);
      if (!best || dev < best.dev - 1e-9) best = { dev: dev, model: m, s: s, tail: tail };
    }
    for (var i = 0; i < models.length; i++) {
      var m = models[i];
      if (!(m.layers > L)) continue;                   // 分片层数必须少于整模型
      if (m.chain && m.chain !== opts.scheme) continue; // 链族门控
      if (ffnForm === 'moe' && m.denseFFN) continue;
      if (ffnForm === 'dense' && m.moeFFN) continue;
      // 末段（卡内含 ArgMax）且模型声明了形态且末 L 层逐位吻合 → 后缀候选
      var canTail = !!(opts.tailCard && m._unitKinds && suffixFormMatches(m, units));
      for (var si = 0; si < stages.length; si++) {
        var s = stages[si];
        if (L < Math.floor(m.layers / s) - slack || L > Math.ceil(m.layers / s) + slack) continue;
        if (canTail) offer(m, s, true);
        if (prefixFormMatches(m, units)) offer(m, s, false);
      }
    }
    if (!best) return null;
    return { model: best.model, layers: best.model.layers,
             ppPrefix: best.tail ? { stage: best.s, layers: L, total: best.model.layers, tail: true }
                                 : { stage: best.s, layers: L, total: best.model.layers } };
  }
  function formMatches(m, units) {
    var uk = m._unitKinds;
    if (!uk) return true; // 模型未声明形态 → 仅层数匹配
    var nS = 0, nP = 0, i;
    for (i = 0; i < units.length; i++) units[i].kind === 'pair' ? nP++ : nS++;
    var mS = 0, mP = 0;
    for (i = 0; i < uk.length; i++) uk[i] === 'single' ? mS++ : mP++;
    if (mS > 0 && mP > 0) { // 混合形态模型（GLM5.1）
      if (nS === 0 || nP === 0) return false;      // 齐整形态实测 → 不匹配
      if (units.length !== uk.length) return false;
      for (var j = 0; j < uk.length; j++) {
        if (uk[j] !== (units[j].kind === 'pair' ? 'pair' : 'single')) return false;
      }
      // GLM5.1 每层 DSA 均有 LightningIndex：SFA 无 Indexer 的 5.2 周期不得命中 5.1
      if (!attnCycleOk(m, units, 0)) return false;
    } else if (mP > 0) { // 全对窗声明（Qwen3.5 系列 / GLM5.2）
      if (nS > 0 && !leadingSinglesOk(m, units, 0)) return false;
      if (!ffnEvidenceOk(m, units)) return false;
      if (!attnCycleOk(m, units, 0)) return false;
    } else if (mS > 0) { // 全单窗声明 → 实测须全单窗
      if (nP > 0) return false;
    }
    return true;
  }
  /** 前缀形态校验（ppPrefixMatch 用）：与 formMatches 同口径，但只校验前 units.length 位
   *  ——分片是模型的前缀，后段未覆盖不参与。FFN 形态证据同样按分片内的对窗表决。 */
  function prefixFormMatches(m, units) {
    var uk = m._unitKinds;
    if (!uk) return true; // 未声明形态 → 仅层数
    var nS = 0, nP = 0, i;
    for (i = 0; i < units.length; i++) units[i].kind === 'pair' ? nP++ : nS++;
    var mS = 0, mP = 0;
    for (i = 0; i < uk.length; i++) uk[i] === 'single' ? mS++ : mP++;
    if (mS > 0 && mP > 0) { // 混合形态（GLM5.1）：前 L 位逐位校验
      if (units.length > uk.length) return false;
      for (var j = 0; j < units.length; j++) {
        if (uk[j] !== (units[j].kind === 'pair' ? 'pair' : 'single')) return false;
      }
      if (!attnCycleOk(m, units, 0)) return false;
    } else if (mP > 0) { // 全对窗声明：分片须全对窗（GLM5.2 允许前缀 FFN 单窗）+ 周期
      if (nS > 0 && !leadingSinglesOk(m, units, 0)) return false;
      if (!ffnEvidenceOk(m, units)) return false;
      if (!attnCycleOk(m, units, 0)) return false;
    } else if (mS > 0) {
      if (nP > 0) return false;
    }
    return true;
  }
  /** 后缀形态校验（ppPrefixMatch 末段分片用）：分片须与模型「末 L 层」逐位一致
   *  （MiniMax-M3 末段 = 全对窗 SA 层；与任何前缀形态不同）。FFN 形态证据按分片
   *  内对窗表决（同前缀口径）。 */
  function suffixFormMatches(m, units) {
    var uk = m._unitKinds;
    if (!uk) return true; // 未声明形态 → 仅层数（与前缀不可区分，由前缀路径处理）
    var L = units.length;
    if (L > uk.length) return false;
    for (var j = 0; j < L; j++) {
      if (uk[uk.length - L + j] !== (units[j].kind === 'pair' ? 'pair' : 'single')) return false;
    }
    var fromIdx = uk.length - L;
    if (m.unitForm === 'pair') {
      var nSufS = 0;
      for (var si = 0; si < units.length; si++) if (units[si].kind !== 'pair') nSufS++;
      if (nSufS > 0 && !leadingSinglesOk(m, units, fromIdx)) return false;
    }
    return ffnEvidenceOk(m, units) && attnCycleOk(m, units, fromIdx);
  }
  /** GLM5.2 前 leadingSingles 层允许单窗（DSA+FFN 未切成对窗，形态会像 5.1）。
   *  fromIdx = 展开表 0 基偏移：仅全局层 1..leadingSingles 可单窗，其余必须对窗。 */
  function leadingSinglesOk(m, units, fromIdx) {
    var lead = m.leadingSingles || 0;
    if (!lead) return false;
    fromIdx = fromIdx || 0;
    for (var i = 0; i < units.length; i++) {
      if (units[i].kind === 'pair') continue;
      if (fromIdx + i >= lead) return false;
    }
    return true;
  }
  /** 对窗 w1 的 MoE 证据表决（Qwen 系 Dense FFN vs MoE 变体判别；整模型/前缀两路复用）：
   *  seg 置 w.moe（MoeGatingTopK/DispatchFFNCombine…），MoE 声明 → 证据须过半；
   *  Dense 声明 → 证据须不过半；无 w1（非链方案合成单位）视为无证据。 */
  function ffnEvidenceOk(m, units) {
    if (!(m.moeFFN || m.denseFFN)) return true;
    var ev = 0, wtot = 0;
    for (var q = 0; q < units.length; q++) {
      if (!units[q].w1) continue;
      wtot++;
      if (units[q].w1.moe) ev++;
    }
    if (m.moeFFN && ev * 2 <= wtot) return false;
    if (m.denseFFN && ev * 2 > wtot) return false;
    return true;
  }
  /** Qwen LA/FA 周期 + GLM5.2 DSA/SFA 周期：模型展开表层型与窗证据对照。
   *  27B = 12×(LA×3+FA×1)；GLM5.2 = DSA×3 + 18×(SFA×3+DSA) + SFA×3。
   *  无 LA/FA/DSA/SFA 层型的模型直接通过。无窗级证据的层跳过（算子改名不误拒）。
   *  fromIdx = 展开表 0 基偏移（整模型/前缀 = 0，PP 末段 = total-L）。 */
  function attnCycleOk(m, units, fromIdx) {
    var exp = m._expanded;
    if (!exp) return true;
    var need = false, t;
    for (t = 1; t <= exp.layers; t++) {
      var ty0 = exp[t] && exp[t].type;
      if (ty0 === 'LA' || ty0 === 'FA' || ty0 === 'DSA' || ty0 === 'SFA') { need = true; break; }
    }
    if (!need) return true;
    fromIdx = fromIdx || 0;
    for (var i = 0; i < units.length; i++) {
      var spec = exp[fromIdx + i + 1];
      if (!spec) return false;
      var ty = spec.type;
      var w0 = units[i].w0;
      if (!w0) continue;
      if (ty === 'FA') { if (!w0.fa) return false; }
      else if (ty === 'LA') { if (w0.fa) return false; }
      else if (ty === 'DSA') { if (w0.sfa && !w0.dsa) return false; } // 仅 SFA 证据、无 Indexer
      else if (ty === 'SFA') { if (w0.dsa) return false; }            // 有 Indexer → 不是 SFA
    }
    return true;
  }
  /** DeepSeek（hc 链）层型证据校验（仅告警，不降级匹配/置信）：
   *  记录级证据门：units 的 w0 全无 idx/comp（旧工具链算子名不含 Indexer/Compressor）
   *  → 直接返回，行为与旧版一致；逐层：w0.idx → 证据型 'C4A'、否则 w0.comp →
   *  'C128A'、两者皆无 → 跳过该层（SWA 层无正向证据，算子改名的 C4A/C128A 层
   *  亦不误报）；证据型 ≠ 模型展开表层型 → 记不符（层号取全局层号，PP 末段分片
   *  由 fromIdx 偏移）。fromIdx = 展开表 0 基偏移（整模型 0 / PP 末段 total-L）。 */
  function hcStructureCheck(model, units, fromIdx, warnings) {
    var exp = model._expanded;
    if (!exp) return;
    var any = false;
    for (var i = 0; i < units.length; i++) {
      if (units[i].w0 && (units[i].w0.idx || units[i].w0.comp)) { any = true; break; }
    }
    if (!any) return; // 记录级证据门：无层型证据 → 不校验（旧数据零扰动）
    fromIdx = fromIdx || 0;
    var bad = [];
    for (var j = 0; j < units.length; j++) {
      var w0 = units[j].w0;
      if (!w0) continue;
      var evTy = w0.idx ? 'C4A' : (w0.comp ? 'C128A' : null);
      if (!evTy) continue; // 无证据层不校验（SWA 无正向证据）
      var spec = exp[fromIdx + j + 1];
      if (spec && spec.type !== evTy) bad.push({ g: fromIdx + j + 1, exp: spec.type, ev: evTy });
    }
    if (!bad.length) return;
    var MAX = 10; // 明细上限（超出折叠），汇总行给全量层数
    var lines = [];
    for (var b = 0; b < Math.min(bad.length, MAX); b++) {
      var x = bad[b];
      var evTxt = x.ev === 'C4A' ? '（检出 Indexer+Compressor）' : '（检出 Compressor、缺 Indexer）';
      var hint = x.exp === 'SWA'
        ? '——前 2 层应为纯稀疏注意（SWA），检出层型证据疑层序错位（或 markers.hc 误配）'
        : (x.exp === 'C4A' && x.ev === 'C128A')
          ? '——疑 Indexer 算子名变更（校准 markers.hc.indexer）或层序错位'
          : '——疑层序错位或 markers.hc 证据误配';
      lines.push('层 ' + x.g + ' 预期 ' + x.exp + '，窗口证据为 ' + x.ev + evTxt + hint);
    }
    if (bad.length > MAX) lines.push('…另有 ' + (bad.length - MAX) + ' 层不符（略）');
    warnings.push('结构证据校验：与 ' + model.id + ' 层型序不符共 ' + bad.length +
      ' 层（匹配按层数保持，仅告警；明细见下）');
    warnings.push.apply(warnings, lines);
  }
  /** GLM5.2 层型/FFN 证据校验（仅告警，不降级）：DSA = Indexer，SFA = 仅 SparseFlashAttention；
   *  前 3 层后半应为 FFN（非 MoE），其后后半应为 MoE。无证据层跳过。 */
  function glmStructureCheck(model, units, fromIdx, warnings) {
    var exp = model._expanded;
    if (!exp) return;
    var any = false;
    for (var i = 0; i < units.length; i++) {
      if (units[i].w0 && (units[i].w0.dsa || units[i].w0.sfa)) { any = true; break; }
    }
    if (!any) return;
    fromIdx = fromIdx || 0;
    var bad = [];
    for (var j = 0; j < units.length; j++) {
      var spec = exp[fromIdx + j + 1];
      if (!spec) continue;
      var w0 = units[j].w0, w1 = units[j].w1;
      var g = fromIdx + j + 1;
      var evTy = w0 && w0.dsa ? 'DSA' : (w0 && w0.sfa ? 'SFA' : null);
      if (evTy && spec.type !== evTy) {
        bad.push({ g: g, exp: spec.type, ev: evTy, why: 'attn' });
      }
      if (w1 && spec.type === 'DSA' && g <= 3 && w1.moe && !w1.ffn) {
        bad.push({ g: g, exp: 'FFN', ev: 'MoE', why: 'ffn' });
      }
      if (w1 && g > 3 && w1.ffn && !w1.moe && (spec.type === 'SFA' || spec.type === 'DSA')) {
        bad.push({ g: g, exp: 'MoE', ev: 'FFN', why: 'moe' });
      }
    }
    if (!bad.length) return;
    var MAX = 10, lines = [];
    for (var b = 0; b < Math.min(bad.length, MAX); b++) {
      var x = bad[b];
      var hint = x.why === 'ffn' ? '——前 3 层应为 DSA+FFN（后半非 MoE）'
        : x.why === 'moe' ? '——该层后半应为 MoE（SFA+MoE / Indexer+SFA+MoE）'
        : (x.exp === 'DSA' ? '——疑缺 LightningIndexer（或误判为 SFA）'
          : '——检出 Indexer，该层应为无 Indexer 的 SFA');
      lines.push('层 ' + x.g + ' 预期 ' + x.exp + '，窗口证据为 ' + x.ev + hint);
    }
    if (bad.length > MAX) lines.push('…另有 ' + (bad.length - MAX) + ' 层不符（略）');
    warnings.push('结构证据校验：与 ' + model.id + ' 层型序不符共 ' + bad.length +
      ' 层（匹配按层数/形态保持，仅告警；明细见下）');
    warnings.push.apply(warnings, lines);
  }
  /** A5-Step 层型/FFN 证据校验（仅告警，不降级）：DSA = FusedInferAttentionScore，
   *  SFA = sparse_attn_prefill / indexer；DSA 后半应为 FFN，SFA 后半应为 MoE。 */
  function stepStructureCheck(model, units, fromIdx, warnings) {
    var exp = model._expanded;
    if (!exp) return;
    var any = false;
    for (var i = 0; i < units.length; i++) {
      if (units[i].w0 && (units[i].w0.dsa || units[i].w0.sfa)) { any = true; break; }
    }
    if (!any) return;
    fromIdx = fromIdx || 0;
    var bad = [];
    for (var j = 0; j < units.length; j++) {
      var spec = exp[fromIdx + j + 1];
      if (!spec) continue;
      var w0 = units[j].w0, w1 = units[j].w1;
      var g = fromIdx + j + 1;
      var evTy = w0 && w0.dsa ? 'DSA' : (w0 && w0.sfa ? 'SFA' : null);
      if (evTy && spec.type !== evTy) {
        bad.push({ g: g, exp: spec.type, ev: evTy, why: 'attn' });
      }
      if (w1 && spec.type === 'DSA' && w1.moe && !w1.ffn) {
        bad.push({ g: g, exp: 'FFN', ev: 'MoE', why: 'ffn' });
      }
      if (w1 && spec.type === 'SFA' && w1.ffn && !w1.moe) {
        bad.push({ g: g, exp: 'MoE', ev: 'FFN', why: 'moe' });
      }
    }
    if (!bad.length) return;
    var MAX = 10, lines = [];
    for (var b = 0; b < Math.min(bad.length, MAX); b++) {
      var x = bad[b];
      var hint = x.why === 'ffn' ? '——DSA 层后半应为 Dense FFN（swiglustep，非 MoE）'
        : x.why === 'moe' ? '——SFA 层后半应为 MoE（MoeGatingTopK / GroupedMatmul）'
        : (x.exp === 'DSA' ? '——疑缺 FusedInferAttentionScore（或误判为 SFA）'
          : '——检出 FIA，该层应为 SFA（sparse_attn_prefill / indexer）');
      lines.push('层 ' + x.g + ' 预期 ' + x.exp + '，窗口证据为 ' + x.ev + hint);
    }
    if (bad.length > MAX) lines.push('…另有 ' + (bad.length - MAX) + ' 层不符（略）');
    warnings.push('结构证据校验：与 ' + model.id + ' 层型序不符共 ' + bad.length +
      ' 层（匹配按层数/形态保持，仅告警；明细见下）');
    warnings.push.apply(warnings, lines);
  }
  /** MoE 实测形态聚合（众数）：各卡 MoE 窗 moeForm 计数取最大（DeepSeek hc 链，
   *  seg 窗证据；无形态证据 → null，旧数据/非 hc 链不展示）。 */
  function dominantMoeForm(segs) {
    var by = Object.create(null), best = null;
    for (var si = 0; si < segs.length; si++) {
      var ws = (segs[si] && segs[si].windows) || [];
      for (var wi = 0; wi < ws.length; wi++) {
        var f = ws[wi].moeForm;
        if (!f) continue;
        by[f] = (by[f] || 0) + 1;
        if (!best || by[f] > by[best]) best = f;
      }
    }
    return best;
  }
  /** 单位形态摘要文本：'3 单窗+75 对窗'（接受 _unitKinds 字符串数组或 units 对象数组；零计数段省略） */
  function unitFormText(uk) {
    if (!uk || !uk.length) return '对窗';
    var s = 0, p = 0;
    for (var i = 0; i < uk.length; i++) {
      var k = typeof uk[i] === 'string' ? uk[i] : uk[i].kind;
      if (k === 'single') s++; else p++;
    }
    var parts = [];
    if (s) parts.push(s + ' 单窗');
    if (p) parts.push(p + ' 对窗');
    return parts.join('+');
  }

  /** 连续切分假设：stage 层数 [n1,n2,...] → 每 stage 全局层号范围 [[start,end],...] */
  function globalRanges(stageCounts) {
    var acc = 0, out = [];
    for (var i = 0; i < stageCounts.length; i++) {
      out.push([acc + 1, acc + stageCounts[i]]);
      acc += stageCounts[i];
    }
    return { ranges: out, total: acc };
  }

  /** ---------- 整模型单文件组装 ---------- */
  /** 标记窗对不上模型时，改用重复算子已经切好的一份前向。 */
  function installRepeatCut(seg) {
    var rm = seg.repeatMatch;
    if (seg.repeatCut || !rm || !rm.cuts || !rm.cuts.length) return false;
    var wins = [];
    for (var ci = 0; ci < rm.cuts.length; ci++) {
      var cut = rm.cuts[ci];
      wins.push({
        k: ci, s: cut.s, e: cut.e, d: cut.e - cut.s, short: false,
        kind: null, role: 'single', fa: false, la: false, moe: false,
        ffn: false, brk: false, spec: false, tail: false
      });
    }
    var pass = {
      k: 0, winLo: 0, winHi: wins.length - 1,
      s: wins[0].s, e: wins[wins.length - 1].e,
      nWin: wins.length, nShort: 0, sampling: false,
      phase: rm.phase || 'prefill', mtp: false
    };
    pass.d = pass.e - pass.s;
    seg.windows = wins;
    seg.passes = [pass];
    if (rm.chain) seg.scheme = rm.chain;
    seg.repeatCut = true;
    return true;
  }

  function buildWhole(rank, models, sem) {
    var seg = rank.seg;
    var warnings = (seg.warnings || []).slice();
    function consider() {
    var modelPasses = [], samplingPasses = [];
    for (var pi = 0; pi < seg.passes.length; pi++) {
      var p = seg.passes[pi];
      // 携带原 seg.passes 下标：primaryIdx 以 seg.passes 下标为准
      (p.sampling ? samplingPasses : modelPasses).push({ pi: pi, p: p });
    }
    // primary = 首个「层数+形态匹配」的 chunk；无匹配则取首个 chunk（unknown）；
    // 整模型未命中时尝试 PP 前缀分片（单卡 whole 开 PP：L = 整模型前 ceil(layers/s) 层）
    var primary = null, primaryIdx = 0, best = null;
    var layers = null, matched = null, ppPrefix = null;
    var skipHead = 0, skipTail = 0, repeated = 0;
    for (var qi = 0; qi < modelPasses.length; qi++) {
      var ws = modelWindowsOfPass(seg, modelPasses[qi].p);
      var u = unitsOfWindows(ws);
      var mm = null;
      var rmCut = seg.repeatCut && seg.repeatMatch && seg.repeatMatch.cuts &&
        u.units.length === seg.repeatMatch.layers;
      if (rmCut) {
        mm = { model: null };
        for (var rmc = 0; rmc < models.length; rmc++) {
          if (models[rmc].id !== seg.repeatMatch.modelId || models[rmc].layers !== seg.repeatMatch.layers) continue;
          mm = { model: models[rmc], layers: seg.repeatMatch.layers, repeats: seg.repeatMatch.repeats || 1 };
          break;
        }
      } else {
        mm = matchModel(u.units, models, null, {
          scheme: seg.scheme, sem: sem,
          tailCard: (seg.markers.argMaxAll || []).length > 0 // 含采样头 = 末 stage 卡（后缀分片判别用）
        }); // 数组形态：层数 + 单位形态 + PP 前/末段分片
      }
      if (!mm.model && !rmCut && seg.repeatMatch && seg.repeatMatch.modelId) {
        var rm = seg.repeatMatch;
        for (var rmi = 0; rmi < models.length; rmi++) {
          if (models[rmi].id !== rm.modelId || models[rmi].layers !== rm.layers) continue;
          if (u.units.length > rm.layers && u.units.length % rm.layers === 0) {
            var head = u.units.slice(0, rm.layers);
            if (formMatches(models[rmi], head)) {
              mm = {
                model: models[rmi],
                layers: rm.layers,
                skipTail: u.units.length - rm.layers,
                repeats: u.units.length / rm.layers
              };
            }
          }
          break;
        }
      }
      if (!layers && mm.model) { // 首个匹配的 chunk = primary
        primary = modelPasses[qi].p; primaryIdx = modelPasses[qi].pi; layers = mm.model.layers;
        matched = mm.model;
        ppPrefix = mm.ppPrefix || null;
        skipHead = mm.skipHead || 0;
        skipTail = mm.skipTail || 0;
        repeated = mm.repeats || 0;
        best = u;
        if (skipHead) best = { units: u.units.slice(skipHead), nPair: u.nPair, nWin: u.nWin, pairForm: u.pairForm };
        else if (skipTail) best = { units: u.units.slice(0, u.units.length - skipTail), nPair: u.nPair, nWin: u.nWin, pairForm: u.pairForm };
        break;
      }
      if (!best) { best = u; primary = modelPasses[qi].p; primaryIdx = modelPasses[qi].pi; }
    }
    return {
      modelPasses: modelPasses, samplingPasses: samplingPasses,
      primary: primary, primaryIdx: primaryIdx, best: best,
      layers: layers, matched: matched, ppPrefix: ppPrefix,
      skipHead: skipHead, skipTail: skipTail, repeated: repeated
    };
    }
    var got = consider();
    if (!got.matched && installRepeatCut(seg)) got = consider();
    var modelPasses = got.modelPasses, samplingPasses = got.samplingPasses;
    var primary = got.primary, primaryIdx = got.primaryIdx, best = got.best;
    var layers = got.layers, matched = got.matched, ppPrefix = got.ppPrefix;
    var skipHead = got.skipHead, skipTail = got.skipTail, repeated = got.repeated;
    if (!primary) { // 无任何 chunk（全采样 chunk 或空）→ 退化
      return {
        form: 'whole', mode: 'degraded',
        model: null, layers: 0, confidence: 'weak',
        // 保留 seg 侧自诊断（标记普查/近似命中提示）——退化视图警告条直接可读缺哪类标记
        warnings: ['无模型 chunk（全为采样 chunk 或无层标记）'].concat(seg.warnings || []),
        summary: { nPass: seg.passes.length }, primary: null,
        // schema 与分层形态对齐（空集合）：UI/迁移路径按统一字段集读取
        primaryIdx: 0, passes: [], layerRefs: [],
        markers: {
          castN: (seg.markers && seg.markers.cast) ? seg.markers.cast.length : 0,
          argMaxExactN: (seg.markers && seg.markers.argMaxExact) ? seg.markers.argMaxExact.length : 0,
          argMaxAllN: (seg.markers && seg.markers.argMaxAll) ? seg.markers.argMaxAll.length : 0
        },
        ranks: [{
          key: rank.key, dir: rank.dir || null, dp: rank.dp || 0, pp: rank.pp || 0,
          tp: rank.tp || 0, dcp: rank.dcp || 0, ep: rank.ep || 0, rn: rank.rn || 0,
          mode: seg.mode, err: null, nKernels: seg.nKernels || 0,
          warnings: seg.warnings || []
        }]
      };
    }
    var conf;
    if (layers) conf = 'exact';
    else {
      layers = best.units.length;
      conf = 'unknown';
      // 层数相同但形态不符（如 78 全对窗 ≠ GLM5.1 的 3 单窗+75 对窗）→ 提示差异
      var sameCnt = [];
      for (var mi = 0; mi < models.length; mi++) {
        if (models[mi].layers === layers) {
          sameCnt.push(models[mi].id + ' 需 ' + unitFormText(models[mi]._unitKinds));
        }
      }
      warnings.push('整模型实测层数 ' + layers + '（' + unitFormText(best.units) +
        '），未命中模型库（可在 models.js 扩展）' +
        (sameCnt.length ? '；层数与 ' + sameCnt.join('/') + ' 相同但单位形态不符' : '') +
        '；若该卡开启了 PP（流水线并行）则仅含部分层（前缀/末段分片未命中），' +
        '导入同 run 全部 stage 卡目录可按各 stage 层数之和重建整模型');
    }
    if (repeated > 1 && matched) {
      warnings.push('同一 chunk 内 ' + matched.id + ' 完整重复 ' + repeated +
        ' 次（没有 slot_mapping 切开），按其中一次的 ' + matched.layers + ' 层识别');
    }
    if (ppPrefix) { // PP 前缀分片命中：单卡只含一个 stage 的层，整模型按推断标注
      // 末 stage 判别：lm_head/采样头只在末 stage 执行 → 卡内含 ArgMax 即尾部分片
      // （首/中段 stage 无采样算子；GLM 中后段因前缀形态不符本就不命中）
      ppPrefix.tail = (seg.markers.argMaxAll || []).length > 0;
      var covLo = ppPrefix.tail ? (matched.layers - ppPrefix.layers + 1) : 1;
      var covHi = ppPrefix.tail ? matched.layers : ppPrefix.layers;
      warnings.push('单卡为 PP ' + (ppPrefix.tail ? '末段' : '') + '分片：仅覆盖 ' + matched.id +
        ' 层 ' + covLo + '-' + covHi + '（' + (ppPrefix.tail ? '后' : '前') + ' ' + ppPrefix.layers +
        '/' + matched.layers + ' 层，推断 PP≥' + ppPrefix.stage + ' 级）；统计与层窗仅含该段，' +
        '架构图淡格为未覆盖层，导入同 run 全部 stage 卡目录可得完整结构');
    }
    // hc 层型证据校验（DeepSeek-V4）：Indexer→C4A / Compressor→C128A 逐层比对模型
    // 展开表（PP 末段分片按全局层号偏移）；仅告警不降级，无证据记录（旧工具链）跳过
    if (conf === 'exact' && matched && matched.chain === 'hc') {
      var offS = (ppPrefix && ppPrefix.tail) ? (matched.layers - best.units.length) : 0;
      hcStructureCheck(matched, best.units, offS, warnings);
    }
    if (conf === 'exact' && matched && matched.chain === 'step' && matched._expanded) {
      var offT = (ppPrefix && ppPrefix.tail) ? (matched.layers - best.units.length) : 0;
      stepStructureCheck(matched, best.units, offT, warnings);
    }
    if (conf === 'exact' && matched && matched.chain === 'glm' && matched._expanded) {
      var hasSfa = false;
      for (var ts = 1; ts <= matched._expanded.layers; ts++) {
        if (matched._expanded[ts].type === 'SFA') { hasSfa = true; break; }
      }
      if (hasSfa) {
        var offG = (ppPrefix && ppPrefix.tail) ? (matched.layers - best.units.length) : 0;
        glmStructureCheck(matched, best.units, offG, warnings);
      }
    }
    // 主模型语义（需求 3.1；seg 时间已归零）。实测锚点均落在层窗外：
    //   Cast 每个 chunk 1 个在首窗前（前处理尾部）；ArgMax 采样簇在末窗 HcPost 之后。
    var mk = seg.markers;
    var pLo = primary.winLo, pHi = primary.winHi;
    // 主模型窗（剔除短窗/投机窗）：MTP 并入 Prefill/Decode 后 chunk 末窗是投机，
    // 结束锚点仍取「末模型窗之后的首个 ArgMax」（主采样），其后才是投机 ArgMax。
    var primWs = modelWindowsOfPass(seg, primary);
    var firstW = primWs.length ? primWs[0] : seg.windows[pLo];
    var lastW = primWs.length ? primWs[primWs.length - 1] : seg.windows[pHi];
    // 结束锚点：优先精确 ArgMaxV2 名，回退子串。取「末窗结束后的首个 ArgMax」（主采样）；
    // 若不存在则取主 chunk 窗界内最后一个（罕见）
    var argIn = mk.argMaxExact.length ? mk.argMaxExact : mk.argMaxAll;
    var anchor = null;
    for (var ai = 0; ai < argIn.length; ai++) {
      if (argIn[ai].s >= lastW.e) { anchor = argIn[ai]; break; }
    }
    if (!anchor) {
      for (var aj = argIn.length - 1; aj >= 0; aj--) {
        if (argIn[aj].s <= lastW.e && argIn[aj].s >= firstW.s) { anchor = argIn[aj]; break; }
      }
    }
    // 起始锚点：Cast 每个 chunk 1 个、位于该 chunk 首窗之前（前处理尾部）——取「首窗之前的
    // 最后一个 Cast」＝primary chunk 的前处理尾（primary 非首 chunk 时 cast[0] 属于更早 chunk，
    // 会错记前处理起点；单 chunk/首 chunk 场景与 cast[0] 等价）
    var anchorCast = null;
    for (var ci = 0; ci < mk.cast.length; ci++) {
      if (mk.cast[ci].s <= firstW.s) anchorCast = mk.cast[ci];
      else break;
    }
    if (!anchorCast && mk.cast.length) anchorCast = mk.cast[0]; // 全部晚于首窗 → 取最早
    // hc（DeepSeek-V4）：前处理锚 = 首窗前最后 aclnnIndex_IndexAiCore_Index（前处理
    // 头；IndexCheck 名不含该子串不误判），缺则回退 Cast（合法版本差异，不告警）
    var anchorIdx = null;
    var useIdx = seg.scheme === 'hc' || seg.scheme === 'qwen' || (matched && matched.preIndex);
    var useSlotPre = seg.scheme === 'step';
    if (useIdx) {
      var mIdx = mk.hcPreStart || [];
      for (var ii = 0; ii < mIdx.length; ii++) {
        if (mIdx[ii].s <= firstW.s) anchorIdx = mIdx[ii];
        else break;
      }
    }
    var anchorSlot = null;
    if (useSlotPre) {
      var mSlot = mk.slotMap || [];
      for (var si = 0; si < mSlot.length; si++) {
        if (mSlot[si].s <= firstW.s) anchorSlot = mSlot[si];
        else break;
      }
    }
    var preAnchor = anchorSlot || anchorIdx || anchorCast; // step=slot；hc/qwen=Index；Cast 回退
    var mainStart = preAnchor ? preAnchor.s : firstW.s;
    var mainEnd = anchor ? anchor.e : lastW.e;
    if (preAnchor === null) {
      warnings.push((useIdx ? '未找到 Cast/Index 前处理起始锚点' : '未找到 Cast 主模型起始锚点') +
        '，以首窗 HcPre 起点代替');
    }
    if (anchor === null) warnings.push('未找到 ArgMax 结束锚点，以末窗 HcPost 结束代替');
    var modelEnd = mainEnd;
    // 投机计数上界 = 下一主模型 chunk 起点：多 chunk 文件后续 chunk 的 ArgMax 属各自 chunk 的主采样，
    // 不得计入本 chunk 投机（MiniMax-M3 decode 多 chunk：每个 chunk modelEnd 后至下一 chunk 前恰 4 个）
    var nextModelS = Infinity;
    for (var npi = 0; npi < modelPasses.length; npi++) {
      if (modelPasses[npi].pi > primaryIdx) { nextModelS = modelPasses[npi].p.s; break; }
    }
    // 后处理末界 = 主 chunk 末个「模型窗」（短窗/模型尾窗剔除同口径）——Qwen 模型尾
    // （final norm + lm_head）窗的耗时归后处理，不算层
    var lastUnitW = primWs.length ? primWs[primWs.length - 1] : lastW;
    // Qwen：前处理 = Index ~ 首层 GemmaRmsNorm（缺 Index 回退 Cast）；
    // 后处理 = 链末 ANB（tail）~ ArgMax。
    // hc（DeepSeek-V4）：前处理 = Index 锚 ~ 首窗 HcPre（有 Index 时带宽口径同 Qwen：
    // 前处理带 ⊂ 主模型时段，modelStartUs = 锚点起点）。
    // 其它链保持 [0, Cast) 与 (末模型窗, ArgMax]。
    var preUs = mainStart;
    var postLo = lastUnitW.e;
    if (seg.scheme === 'qwen') {
      var qPre = anchorIdx || anchorCast;
      if (qPre) preUs = Math.max(0, firstW.s - qPre.s);
      for (var ti = primary.winHi; ti >= primary.winLo; ti--) {
        var tw = seg.windows[ti];
        if (tw && tw.tail && !tw.spec) { postLo = tw.s; break; }
      }
    } else if (seg.scheme === 'step' && anchorSlot) {
      preUs = Math.max(0, firstW.s - anchorSlot.s);
    } else if ((seg.scheme === 'hc' || (matched && matched.preIndex)) && anchorIdx) {
      preUs = Math.max(0, firstW.s - anchorIdx.s);
    }
    // 投机推理 = 主模型结束锚点之后、下一主模型 chunk 之前的每个 ArgMax（每多一个计 1 次）
    var argAfter = argIn.filter(function (a) { return a.s > modelEnd && a.s < nextModelS; });
    var specSteps = specStepsOf(seg);
    return {
      form: 'whole',
      mode: 'layered',
      confidence: conf,
      model: conf === 'exact' ? matched : null,
      layers: layers,
      ppPrefix: ppPrefix,
      warnings: warnings,
      primaryIdx: primaryIdx,
      summary: {
        nModelPass: modelPasses.length,
        nSamplingPass: samplingPasses.length,
        modelStartUs: mainStart,           // 归零时间
        modelEndUs: mainEnd,
        preUs: preUs,                      // Qwen = Index~Gemma（缺则 Cast）；其余 = [0, Cast)
        postUs: mainEnd - postLo,          // Qwen 有 tail 时从末 ANB 起；否则末模型窗末
        specCount: argAfter.length,        // 主 chunk 结束锚点之后的 ArgMax = 投机推理次数
        argMaxTotal: argIn.length,
        mtpN: specSteps.length,            // FA+MoE / SWA+MoE 投机步数（结构口径；无则 0）
        specSteps: specSteps,
        moeForm: dominantMoeForm([seg])    // MoE 实测形态（众数；hc 链无证据时 null）
      },
      passes: seg.passes.map(function (p, i) {
        var ws = modelWindowsOfPass(seg, p);
        var u = unitsOfWindows(ws);
        var isPrimary = i === primaryIdx;
        return {
          k: i + 1, sampling: !!p.sampling, isPrimary: isPrimary, phase: p.phase || null,
          mtp: !!p.mtp, specStep: p.specStep || 0,
          nWin: p.nWin, nShort: p.nShort, s: p.s, e: p.e, d: p.d,
          layerUnits: (function () {
            var nU = u.units.length;
            if (isPrimary && skipHead) nU -= skipHead;
            else if (isPrimary && skipTail) nU -= skipTail;
            return nU;
          })(), pairForm: u.pairForm
        };
      }),
      // UI 树层节点数据源（primary chunk）：层号 = 全局层号（末段分片 j → total-L+j，前缀 1 起）
      layerRefs: (function () {
        var ws = modelWindowsOfPass(seg, primary);
        var u = unitsOfWindows(ws);
        var units = u.units;
        if (skipHead) units = units.slice(skipHead);
        else if (skipTail) units = units.slice(0, units.length - skipTail);
        var off = (ppPrefix && ppPrefix.tail) ? (ppPrefix.total - units.length) : 0;
        return units.map(function (unit, j) {
          return { j: j + 1 + off, kind: unit.kind, w0: unit.w0.k, w1: unit.w1 ? unit.w1.k : -1 };
        });
      })(),
      markers: {
        castN: mk.cast.length,
        argMaxExactN: mk.argMaxExact.length,
        argMaxAllN: mk.argMaxAll.length
      },
      ranks: [{
        key: rank.key, dir: rank.dir || null, dp: rank.dp || 0, pp: rank.pp || 0,
        tp: rank.tp || 0, dcp: rank.dcp || 0, ep: rank.ep || 0, rn: rank.rn || 0,
        mode: seg.mode, err: null, nKernels: seg.nKernels || 0,
        warnings: seg.warnings || []
      }]
    };
  }

  /** ---------- 分卡 run 组装 ---------- */
  function buildRun(ranks, models, sem) {
    var warnings = [];
    var stageMap = new Map(); // pp -> { pp, ranks:[...], rep }
    for (var i = 0; i < ranks.length; i++) {
      var r = ranks[i];
      if (r.err) {
        warnings.push(r.dir + ': 解析失败（' + r.err + '）');
        continue;
      }
      var s = stageMap.get(r.pp);
      if (!s) { s = { pp: r.pp, ranks: [] }; stageMap.set(r.pp, s); }
      s.ranks.push(r);
    }
    var stages = Array.from(stageMap.values()).sort(function (a, b) { return a.pp - b.pp; });
    // 每 stage 代表卡：mode==='layered' 且层窗最多的 rank 中最小的 rank 号；全 error/noMarkers → 无
    var stageReps = [], stageLayerCounts = [];
    var evWin = 0, evMoe = 0; // 对窗 w1 MoE 证据累计（Qwen 系 Dense/MoE 同层数变体判别）
    for (var si = 0; si < stages.length; si++) {
      var st = stages[si];
      var reps = st.ranks.filter(function (r) {
        return r.seg && r.seg.mode === 'layered';
      }).sort(function (a, b) { return (b.seg ? b.seg.windows.length : 0) - (a.seg ? a.seg.windows.length : 0) || a.rn - b.rn; });
      var rep = reps[0] || null;
      stageReps.push(rep);
      if (!rep) {
        var wmsg = 'pp' + st.pp + ' 无分层标记（可能为纯通信卡），不参与层重建';
        // 检出疑似层标记但未成形（算子名与 markers 不符或链不完整）→ 附普查提示
        var prR = null;
        for (var pri = 0; pri < st.ranks.length; pri++) {
          if (st.ranks[pri].seg) { prR = st.ranks[pri].seg; break; }
        }
        if (prR && prR.probe) {
          var prNz = [];
          if (prR.probe.hc) prNz.push('HcPre/HcPost×' + prR.probe.hc);
          if (prR.probe.gemma) prNz.push('GemmaRmsNorm×' + prR.probe.gemma);
          if (prR.probe.norm) prNz.push('RmsNorm×' + prR.probe.norm);
          if (prR.probe.anb) prNz.push('AddRmsNormBias×' + prR.probe.anb);
          if (prR.probe.tail) prNz.push('MatmulCommon_MatMulV2×' + prR.probe.tail);
          if (prNz.length) wmsg += '；检出疑似标记 ' + prNz.join('/') +
            '（组合不齐或算子名与 js/models.js markers 不符，链未成形）';
        }
        warnings.push(wmsg);
        stageLayerCounts.push(0);
        continue;
      }
      // 该 stage 各 chunk 的层单位数（剔除采样 chunk 与短窗）；同时累计对窗 w1 的
      // MoE 证据（非 Qwen 方案窗无 moe 标记 → 恒 0，不影响 DeepSeek/GLM 匹配）
      var altStages = [], passPhases = [], passUnits = [];
      rep.seg.passes.forEach(function (p) {
        if (p.sampling) return;
        var ws = modelWindowsOfPass(rep.seg, p);
        var u = unitsOfWindows(ws);
        for (var ui = 0; ui < u.units.length; ui++) {
          if (!u.units[ui].w1) continue;
          evWin++;
          if (u.units[ui].w1.moe) evMoe++;
        }
        if (u.units.length > 0) {
          altStages.push(u.units.length);
          passPhases.push(p.phase || null);
          passUnits.push(u.units);
        }
      });
      // 一致性：多数 chunk 须同单位数
      var tally = Object.create(null);
      for (var t = 0; t < altStages.length; t++) tally[altStages[t]] = (tally[altStages[t]] || 0) + 1;
      var bestN = 0, bestC = 0;
      for (var k2 in tally) {
        if (tally[k2] > bestC) { bestC = tally[k2]; bestN = +k2; }
      }
      if (altStages.length && bestC / altStages.length < 0.8) {
        warnings.push('pp' + st.pp + '（' + rep.dir + '）各 chunk 层数不稳定，整模型重建置信降级');
      }
      var modalUnits = null;
      for (var pu = 0; pu < passUnits.length; pu++) {
        if (passUnits[pu].length === bestN) { modalUnits = passUnits[pu]; break; }
      }
      stageLayerCounts.push(bestN);
      st._perPass = altStages;
      st._phases = passPhases;
      st._modalN = bestN;
      st._modalUnits = modalUnits;
      st._rep = rep;
    }
    var totalLayers = stageLayerCounts.reduce(function (a, b) { return a + b; }, 0);
    // 链族门控方案：取首个可用代表卡的 seg.scheme（同一 run 各卡同工具链；无分层卡
    // scheme=null 不过滤——门控仅对声明了 chain 的模型生效）
    var runScheme = null;
    for (var rs = 0; rs < stageReps.length; rs++) {
      if (stageReps[rs] && stageReps[rs].seg && stageReps[rs].seg.scheme) {
        runScheme = stageReps[rs].seg.scheme;
        break;
      }
    }
    // 后半模块形态表决（仅影响声明了 denseFFN/moeFFN 的 Qwen 系模型；无对窗证据
    // （Hc 方案窗）→ null 不过滤，DeepSeek/GLM 按层数照常匹配）
    var ffnForm = evWin > 0 && evMoe * 2 > evWin ? 'moe' : (evWin > 0 ? 'dense' : null);
    // 跨 stage 拼接模态 chunk 单位（GLM5.1 混合形态 vs GLM5.2 全对窗同 78 层；拼接失败回退计数）
    var runUnits = [];
    for (var ru = 0; ru < stages.length; ru++) {
      if (stages[ru]._modalUnits) runUnits.push.apply(runUnits, stages[ru]._modalUnits);
    }
    var mm = (runUnits.length === totalLayers && runUnits.length > 0)
      ? matchModel(runUnits, models, ffnForm, { scheme: runScheme, sem: sem, noPpPrefix: true })
      : matchModel(totalLayers, models, ffnForm, { scheme: runScheme, sem: sem });
    var conf = mm.model ? 'exact' : 'unknown';
    if (totalLayers === 0) conf = 'weak';
    // chunk 间一致性（exact/weak 判定）：Σ_s perPass[k] 对所有 k 恒等？个别 chunk 因 profiler
    // 丢行层数不完整（实测 MiniMax rank 卡 29 模型 chunk 中 1-2 chunk 缺 7-16 层）——对齐 chunk
    // 占比 ≥80%（与模态层数判定同阈值）时剔除残 chunk 保 exact 仅告警；否则 weak 放弃重建
    var Pmin = Infinity;
    for (var si2 = 0; si2 < stages.length; si2++) {
      var rep2 = stageReps[si2];
      if (!rep2) continue;
      Pmin = Math.min(Pmin, stages[si2]._perPass.length);
    }
    if (!isFinite(Pmin)) Pmin = 0;
    var badKs = [];
    if (Pmin > 0) {
      for (var ck = 0; ck < Pmin; ck++) {
        var sum = 0;
        for (var si3 = 0; si3 < stages.length; si3++) {
          if (!stageReps[si3]) continue;
          sum += stages[si3]._perPass[ck];
        }
        if (sum !== totalLayers) badKs.push(ck);
      }
    }
    if (badKs.length && Pmin > 0 && badKs.length / Pmin < 0.2) {
      for (var si4 = 0; si4 < stages.length; si4++) { // 各 stage 同步剔除残 chunk（保持序号对齐）
        if (!stageReps[si4]) continue;
        var keep = [], keepPh = [];
        for (var ck2 = 0; ck2 < Pmin; ck2++) {
          if (badKs.indexOf(ck2) >= 0) continue;
          keep.push(stages[si4]._perPass[ck2]);
          keepPh.push((stages[si4]._phases || [])[ck2] || null);
        }
        stages[si4]._perPass = keep;
        stages[si4]._phases = keepPh;
      }
      warnings.push(badKs.length + '/' + Pmin + ' 个 chunk 层数不完整（Σ≠' + totalLayers +
        '，疑似 profiler 丢行），已剔除不参与层对齐');
      Pmin -= badKs.length; // 对齐 chunk 数（summary.chunkN/Pmin 用剔除后口径）
      badKs = [];
    }
    var allConsistent = Pmin > 0 && !badKs.length;
    if (!allConsistent) {
      conf = 'weak';
      warnings.push('各 stage chunk 序号无法对齐到恒定层数（Σ_s≠层数或 chunk 数不齐），放弃整模型重建，仅逐卡视图');
    }
    if (!mm.model && totalLayers > 0) {
      warnings.push('分卡实测总层数 ' + totalLayers + '，未命中模型库（可在 models.js 扩展）');
    }
    var ranges = globalRanges(stageLayerCounts);

    // 组装 stageBlocks 树数据
    var stagesOut = [];
    for (var so = 0; so < stages.length; so++) {
      var s2 = stages[so], rp = stageReps[so];
      stagesOut.push({
        pp: s2.pp,
        nRank: s2.ranks.length,
        repKey: rp ? rp.key : null,
        repDir: rp ? rp.dir : null,
        layerRange: conf === 'weak' ? [0, 0] : ranges.ranges[so],
        modalLayers: s2._modalN || 0,
        perPass: s2._perPass || [],
        passPhases: s2._phases || [],   // 各模型 chunk 相位（'prefill'|'decode'|null，与 perPass 同序）
        commOnly: !rp,
        altKeys: rp ? s2.ranks.filter(function (x) { return x !== rp; })
                          .map(function (x) { return { key: x.key, dir: x.dir, mode: x.seg ? x.seg.mode : 'error' }; })
                    : []
      });
    }
    var sampleInfo = [];
    for (var s2i = 0; s2i < stages.length; s2i++) {
      var rp2 = stageReps[s2i];
      if (!rp2) continue;
      var nSamp = 0, nArg = 0;
      for (var pj = 0; pj < rp2.seg.passes.length; pj++) {
        if (rp2.seg.passes[pj].sampling) nSamp++;
      }
      nArg = rp2.seg.markers.argMaxAll.length;
      sampleInfo.push({ pp: stages[s2i].pp, nSamplingPass: nSamp, argMaxN: nArg });
    }

    return {
      form: 'run',
      mode: totalLayers === 0 ? 'degraded' : 'layered',
      confidence: conf,
      model: mm.model || null,
      layers: mm.model ? mm.layers : totalLayers,
      warnings: warnings,
      summary: {
        nStage: stages.length,
        Pmin: Pmin,
        chunkN: Pmin,
        perStage: sampleInfo,
        moeForm: dominantMoeForm(stageReps.map(function (rp) { return rp ? rp.seg : null; }))
      },
      stages: stagesOut,
      stageCounts: stageLayerCounts,
      ranges: ranges.ranges,
      ranks: ranks.map(function (r) {
        return {
          key: r.key, dir: r.dir, dp: r.dp, pp: r.pp, tp: r.tp, dcp: r.dcp, ep: r.ep, rn: r.rn,
          mode: r.seg ? r.seg.mode : 'error', err: r.err || null,
          nKernels: r.seg ? r.seg.nKernels : 0,
          warnings: r.seg ? (r.seg.warnings || []) : []
        };
      })
    };
  }

  /** ---------- 汇总入口（worker/主线程解析完成后调用一次） ----------
   * opts: { form:'whole'|'run', ranks:[...rank 输入], models, sem }
   * rank 输入: { key, dir, dp,pp,tp,dcp,ep,rn, seg|err }
   */
  function assemble(opts) {
    var ranks = (opts.ranks || []).map(normRank);
    var rec = opts.form === 'run'
      ? buildRun(ranks, opts.models, opts.sem)
      : buildWhole(ranks[0], opts.models, opts.sem);
    if (rec.form === 'run') rec.name = opts.name || null;
    else rec.name = opts.name || (ranks[0] ? ranks[0].dir : null);
    rec.form = opts.form;
    rec._ver = ENGINE_VER; // 引擎版本戳：旧记录打开时据此触发自动迁移
    return rec;
  }

  return {
    assemble: assemble,
    buildWhole: buildWhole,
    buildRun: buildRun,
    modelWindowsOfPass: modelWindowsOfPass,
    unitsOfWindows: unitsOfWindows,
    specStepsOf: specStepsOf,
    matchModel: matchModel,
    ppPrefixMatch: ppPrefixMatch,
    globalRanges: globalRanges,
    unitFormText: unitFormText,
    hcStructureCheck: hcStructureCheck,
    glmStructureCheck: glmStructureCheck,
    dominantMoeForm: dominantMoeForm,
    ENGINE_VER: ENGINE_VER
  };
});
