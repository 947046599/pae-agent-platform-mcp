/* format.js — 数字/单位格式化 + source 徽标中文映射。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { roundN } = KVC.util;

  function fmtNum(x, digits) {
    if (x === null || x === undefined || Number.isNaN(x)) return "—";
    if (digits === undefined) digits = 2;
    const v = Number(x);
    if (Number.isInteger(v)) return String(v);
    const s = roundN(v, digits);
    return String(s);
  }

  function fmtGiB(x, digits) {
    if (x === null || x === undefined) return "—";
    return fmtNum(x, digits === undefined ? 2 : digits) + " GiB";
  }

  function fmtBytes(x) {
    if (x === null || x === undefined) return "—";
    const v = Number(x);
    if (v >= 1073741824) return fmtNum(v / 1073741824, 2) + " GiB";
    if (v >= 1048576) return fmtNum(v / 1048576, 2) + " MiB";
    if (v >= 1024) return fmtNum(v / 1024, 2) + " KiB";
    return fmtNum(v, 0) + " B";
  }

  function fmtTokens(x) {
    if (x === null || x === undefined) return "—";
    const v = Number(x);
    if (Number.isNaN(v)) return "—";
    // 完整数字(千分位分组),不用 万/亿 缩写
    return Math.trunc(v).toLocaleString("en-US");
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function escapeAttr(s) {
    return escapeHtml(s).replace(/"/g, "&quot;");
  }

  KVC.format = { fmtNum, fmtGiB, fmtBytes, fmtTokens, escapeHtml, escapeAttr };
})(globalThis);
