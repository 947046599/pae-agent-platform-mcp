/* util.js — PA 命名空间初始化、格式化与通用工具
 * 双挂载：浏览器 window.PA.util / Node globalThis.PA.util（CommonJS require 亦可）
 * 加载顺序：util.js 必须最先加载 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.util = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  // ---------------- 基础 ----------------
  function isNum(x) { return typeof x === 'number' && isFinite(x); }

  /** 时间格式化：µs -> "1.23 ms" / "345.6 µs" / "1.02 s" */
  function fmtUs(x) {
    if (!isNum(x)) return '-';
    var ax = Math.abs(x);
    if (ax >= 1e6) return (x / 1e6).toFixed(2) + ' s';
    if (ax >= 1000) return (x / 1000).toFixed(2) + ' ms';
    if (ax >= 1) return x.toFixed(1) + ' µs';
    return x.toFixed(3) + ' µs';
  }

  function fmtNum(x, digits) {
    if (!isNum(x)) return '-';
    digits = digits == null ? 2 : digits;
    return Number(x.toFixed(digits)).toLocaleString('en-US');
  }

  /** 百分比显示。实测 ratio 值域 [0,1]（probe 结论段）；兼容量纲偏移：>2 视为已是 0-100 */
  function fmtRatio(x) {
    if (!isNum(x)) return '-';
    var v = Math.abs(x) > 2 ? x : x * 100;
    return clamp(v, 0, 100).toFixed(1) + '%';
  }

  /** HTML 转义（UI 拼接 innerHTML 用） */
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  /** 短哈希（数据集 id 用） */
  function hash6(s) {
    var h = 0;
    for (var i = 0; i < s.length; i++) { h = ((h << 5) - h + s.charCodeAt(i)) | 0; }
    var v = (h >>> 0).toString(36);
    while (v.length < 6) v = '0' + v;
    return v.slice(0, 6);
  }

  function nowBase36() { return Date.now().toString(36); }

  // ---------------- 字符串驻留（kernel Name 高频复用） ----------------
  function makeIntern() {
    var map = Object.create(null);
    var n = 0;
    return {
      get: function (s) { return map[s] || (map[s] = s, s); },
      count: function () { return n; }
    };
  }

  // ---------------- 字符串匹配 ----------------
  /** 规范化列名：小写 + 去非字母数字 */
  function normName(s) {
    return String(s).toLowerCase().replace(/[^a-z0-9]/g, '');
  }
  function normLabel(s) {
    return String(s).toLowerCase().replace(/[^a-z0-9一-鿿]/g, '');
  }

  // ---------------- 数组工具 ----------------
  function sum(arr) {
    var s = 0;
    for (var i = 0; i < arr.length; i++) s += arr[i];
    return s;
  }
  function avg(arr) {
    if (!arr.length) return null;
    return sum(arr) / arr.length;
  }
  /** 变异系数（std/mean），评估一组窗口计数序列的均匀性 */
  function cv(arr) {
    var m = avg(arr);
    if (!m || arr.length < 2) return 0;
    var v = 0;
    for (var i = 0; i < arr.length; i++) { var d = arr[i] - m; v += d * d; }
    return Math.sqrt(v / (arr.length - 1)) / m;
  }

  function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }

  // ---------------- 简单进度事件（浏览器 worker 与主线程共用接口） ----------------
  function makeEmitter() {
    var cbs = [];
    return {
      on: function (fn) { cbs.push(fn); return fn; },
      off: function (fn) { var i = cbs.indexOf(fn); if (i >= 0) cbs.splice(i, 1); },
      emit: function (ev) { for (var i = 0; i < cbs.length; i++) { try { cbs[i](ev); } catch (e) { /* ignore */ } } }
    };
  }

  // ---------------- 日志（浏览器 console / Node stdout） ----------------
  function log(kind, msg) {
    var line = '[PA:' + kind + '] ' + msg;
    if (typeof console !== 'undefined' && console.log) console.log(line);
  }
  function warn(msg) { log('warn', msg); }

  return {
    isNum: isNum,
    fmtUs: fmtUs,
    fmtNum: fmtNum,
    fmtRatio: fmtRatio,
    hash6: hash6,
    esc: esc,
    nowBase36: nowBase36,
    makeIntern: makeIntern,
    normName: normName,
    normLabel: normLabel,
    sum: sum,
    avg: avg,
    cv: cv,
    clamp: clamp,
    makeEmitter: makeEmitter,
    log: log,
    warn: warn
  };
});
