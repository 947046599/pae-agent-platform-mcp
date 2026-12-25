/* parse.worker.js — classic Web Worker：kernel_details.csv → seg 精简核心
 *
 * 为什么 classic：file://下 ES module worker 被禁（CORS），importScripts 可用。
 * 主线程 <script> 载入 util→csv→models→seg→stats 后，再 new Worker('parse.worker.js')，
 * 本文件用 importScripts 相对路径再载入同一批公共脚本（浏览器按需去重执行）。
 *
 * 协议（onmessage / postMessage）：
 *   {cmd:'parse-rank', id, dir, key, text}   → {id, ok:true, seg:<精简 seg>}
 *                                             | {id, ok:false, err:<文案>}
 *   seg 精简核心：windows/passes/markers/… 纯数据（无 rows/map 大引用），
 *   直接满足 dataset.assemble 的 rank.seg 输入；算子明细统计由主线程
 *   解压 gzip blob 后重新聚合（stats.js），不驻留 worker。
 */
'use strict';

/* 相对路径按 parse.worker.js 所在目录（js/）解析 */
var BASE = '';
if (typeof importScripts === 'function') {
  importScripts('util.js', 'csv.js', 'models.js', 'structure-path.js', 'layer-repeat.js', 'seg.js', 'stats.js');
} else if (typeof require === 'function') {
  // Node 测试直调 parseText（不启用 worker 运行时）
  var csv = require('./csv.js');
  var models = require('./models.js');
  require('./structure-path.js');
  require('./layer-repeat.js');
  var segMod = require('./seg.js');
  var stats = require('./stats.js');
}

function ctx() {
  if (typeof require === 'function' && typeof importScripts !== 'function') {
    return { csv: csv, models: models, seg: segMod, stats: stats };
  }
  var g = typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : window);
  return { csv: g.PA.csv, models: g.PA.models, seg: g.PA.seg, stats: g.PA.stats };
}

/** 精简 seg 结果 → 可投递纯数据（去掉 rows/map/preIdx/postIdx/ri） */
function slimSeg(seg) {
  return {
    nKernels: seg.nKernels,
    nWithTime: seg.nWithTime,
    minStart: seg.minStart,
    mode: seg.mode,
    scheme: seg.scheme || null,
    probe: seg.probe || null,
    unpairedPre: seg.unpairedPre,
    unpairedPost: seg.unpairedPost,
    warnings: seg.warnings || [],
    windows: seg.windows.map(function (w) {
      return { k: w.k, s: w.s, e: w.e, d: w.d, short: w.short, kind: w.kind || null,
               role: w.role || null, moe: !!w.moe, fa: !!w.fa, la: !!w.la, ffn: !!w.ffn,
               brk: !!w.brk, tail: !!w.tail,
               spec: !!w.spec, specStep: w.specStep || 0, specPost: !!w.specPost,
               specPreS: w.specPreS != null ? w.specPreS : null,
               specPreE: w.specPreE != null ? w.specPreE : null,
               specPostS: w.specPostS != null ? w.specPostS : null,
               specPostE: w.specPostE != null ? w.specPostE : null,
               idx: !!w.idx, comp: !!w.comp, sa: !!w.sa,          // hc 层型证据
               dsa: !!w.dsa, sfa: !!w.sfa,                       // GLM5.2 / A5-Step 层型证据
               moeForm: w.moeForm || null };                       // hc/GLM MoE 实测形态
    }),
    passes: seg.passes.map(function (p) {
      return { k: p.k, s: p.s, e: p.e, d: p.d, nWin: p.nWin, nShort: p.nShort,
               sampling: !!p.sampling, winLo: p.winLo, winHi: p.winHi,
               phase: p.phase || null, mtp: !!p.mtp, specStep: p.specStep || 0 };
    }),
    markers: {
      cast: seg.markers.cast.map(function (m) { return { s: m.s, e: m.e }; }),
      argMaxExact: seg.markers.argMaxExact.map(function (m) { return { s: m.s, e: m.e }; }),
      argMaxAll: seg.markers.argMaxAll.map(function (m) { return { s: m.s, e: m.e }; }),
      hcPreStart: (seg.markers.hcPreStart || []).map(function (m) { return { s: m.s, e: m.e }; }),
      slotMap: (seg.markers.slotMap || []).map(function (m) { return { s: m.s, e: m.e }; })
    },
    repeatMatch: seg.repeatMatch || null,
    repeatCut: !!seg.repeatCut
  };
}

/** 完整解析（rows/map 保留；UI 主线程算子条带/统计表用）。text → seg 或抛异常 */
function parseFull(text, dir) {
  var C = ctx();
  var sem = C.models && C.models.SEMANTICS;
  var rows = C.csv.parseCsvText(text);
  if (!rows.length) return { rows: rows, err: '文件为空' };
  var map = C.csv.buildHeaderMap(rows[0], C.stats.headerWanted(sem));
  var seg = C.seg.parse(rows, map, sem, {});
  seg.rows = rows; seg.map = map;
  return seg;
}

/** 纯函数入口（Node 测试 / 主线程回退共用）：text → {seg 精简} 或 {err} */
function parseText(text, dir) {
  try {
    var seg = parseFull(text, dir);
    if (seg.err) return { err: seg.err };
    return { seg: slimSeg(seg) };
  } catch (e) {
    return { err: (dir || '') + ' 解析异常：' + (e && e.message ? e.message : e) };
  }
}

if (typeof importScripts === 'function' && typeof self !== 'undefined') {
  self.onmessage = function (e) {
    var msg = e.data || {};
    if (msg.cmd === 'shutdown') { self.close(); return; }
    if (msg.cmd !== 'parse-rank') { self.postMessage({ id: msg.id, ok: false, err: '未知命令 ' + msg.cmd }); return; }
    var r = parseText(msg.text || '', msg.dir || '');
    self.postMessage({ id: msg.id, ok: !r.err, seg: r.seg || null, err: r.err || null });
  };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { parseText: parseText, parseFull: parseFull, slimSeg: slimSeg };
} else if (typeof importScripts !== 'function') {
  // 主线程 classic <script> 场景：直接暴露 parseText/parseFull
  // （Node/worker 分支上方已各自 return）
  var gMain = typeof globalThis !== 'undefined' ? globalThis
            : typeof self !== 'undefined' ? self : window;
  (gMain.PA = gMain.PA || {}).parse = { parseText: parseText, parseFull: parseFull };
}
