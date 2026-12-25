/* Host CPU scheduler analysis — duration / number helpers. */
(function (global) {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDur(us) {
    var n = Number(us) || 0;
    var sign = n < 0 ? "-" : "";
    n = Math.abs(n);
    if (n < 1000) return sign + (Math.round(n * 10) / 10) + " µs";
    if (n < 1e6) return sign + (n / 1000).toFixed(n < 10000 ? 2 : 1) + " ms";
    if (n < 1e9) return sign + (n / 1e6).toFixed(n < 1e7 ? 2 : 1) + " s";
    return sign + (n / 6e7).toFixed(2) + " min";
  }

  function fmtPct(p) {
    var n = Number(p);
    if (!isFinite(n)) return "—";
    return n.toFixed(n >= 10 ? 1 : 2) + "%";
  }

  function fmtInt(n) {
    var s = String(Math.trunc(Number(n) || 0));
    return s.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  global.HA = global.HA || {};
  global.HA.format = { esc: esc, fmtDur: fmtDur, fmtPct: fmtPct, fmtInt: fmtInt };
})(typeof globalThis !== "undefined" ? globalThis : window);
