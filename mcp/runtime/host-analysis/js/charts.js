/* Figure-2 style PID metric bar panels (matplotlib-like). */
(function (global) {
  "use strict";

  var PAGE = 16;

  function isDark() {
    return document.documentElement.classList.contains("pae-theme-dark");
  }

  function css(name, fallback) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (v && v.trim()) || fallback;
  }

  function fmtTick(v) {
    var n = Number(v) || 0;
    if (Math.abs(n) >= 100) return String(Math.round(n));
    if (Math.abs(n - Math.round(n)) < 1e-6) return String(Math.round(n));
    return (Math.round(n * 10) / 10).toFixed(1);
  }

  function niceMax(max) {
    if (!(max > 0)) return 1;
    var exp = Math.pow(10, Math.floor(Math.log10(max)));
    var n = max / exp;
    var nice = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
    return nice * exp;
  }

  function pidMetrics(canvas, spec) {
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    var labels = spec.labels || [];
    var panels = spec.panels || [];
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    var cssW = canvas.clientWidth || 640;
    var cssH = canvas.clientHeight || 900;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    var bg = css("--bg0", "#fff");
    var fg = css("--heading", "#0f172a");
    var muted = css("--fg3", "#64748b");
    var axis = css("--canvas-axis", "#c9d4e3");
    var bar = isDark() ? "#6ea8ff" : "#4c78f5";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    var titleH = 28;
    ctx.fillStyle = fg;
    ctx.font = "600 14px " + css("--sans", "sans-serif");
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(spec.title || "PID Metrics", cssW / 2, 6);

    var nPanel = Math.max(1, panels.length);
    var bodyH = cssH - titleH;
    var slotH = bodyH / nPanel;
    var padL = 72, padR = 16, padT = 22, padB = 36;
    var n = labels.length;
    var innerW = Math.max(10, cssW - padL - padR);

    for (var p = 0; p < nPanel; p++) {
      var panel = panels[p];
      var values = panel.values || [];
      var top = titleH + slotH * p;
      var innerH = Math.max(10, slotH - padT - padB);
      var max = 0;
      for (var i = 0; i < n; i++) {
        var v = Number(values[i]) || 0;
        if (v > max) max = v;
      }
      max = niceMax(max);
      var y0 = top + padT;

      ctx.fillStyle = fg;
      ctx.font = "600 12px " + css("--sans", "sans-serif");
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(panel.title || "", cssW / 2, top + 2);

      ctx.strokeStyle = axis;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y0);
      ctx.lineTo(padL, y0 + innerH);
      ctx.lineTo(padL + innerW, y0 + innerH);
      ctx.stroke();

      ctx.font = "10px " + css("--sans", "sans-serif");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (var t = 0; t <= 4; t++) {
        var y = y0 + innerH - (innerH * t) / 4;
        ctx.strokeStyle = axis;
        ctx.globalAlpha = 0.4;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + innerW, y);
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.fillStyle = muted;
        ctx.fillText(fmtTick(max * t / 4), padL - 6, y);
      }
      if (panel.ylabel) {
        ctx.save();
        ctx.translate(12, y0 + innerH / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillStyle = muted;
        ctx.font = "10px " + css("--sans", "sans-serif");
        ctx.fillText(panel.ylabel, 0, 0);
        ctx.restore();
      }

      var gap = n ? innerW / n : innerW;
      var barW = Math.max(8, Math.min(28, gap * 0.55));
      for (i = 0; i < n; i++) {
        v = Number(values[i]) || 0;
        var h = innerH * (v / max);
        var x = padL + gap * i + (gap - barW) / 2;
        var yb = y0 + innerH - h;
        ctx.fillStyle = bar;
        if (h > 0) ctx.fillRect(x, yb, barW, Math.max(h, 1));
        ctx.fillStyle = muted;
        ctx.font = "10px " + css("--sans", "sans-serif");
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(fmtTick(v), x + barW / 2, yb - 2);
        ctx.save();
        ctx.fillStyle = fg;
        ctx.textBaseline = "top";
        ctx.fillText(String(labels[i] || ""), x + barW / 2, y0 + innerH + 6);
        ctx.restore();
      }
    }
  }

  global.HA = global.HA || {};
  global.HA.charts = {
    PAGE: PAGE,
    pidMetrics: pidMetrics,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
