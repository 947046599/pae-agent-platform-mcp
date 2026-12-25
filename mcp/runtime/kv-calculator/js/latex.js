/* latex.js — 轻量级离线 LaTeX 数学公式渲染器（零外部依赖，浏览器与 Node 单测均可直接运行）。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});

  function escHtml(s) {
    if (KVC.format && typeof KVC.format.escapeHtml === "function") {
      return KVC.format.escapeHtml(s);
    }
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function escAttr(s) {
    if (KVC.format && typeof KVC.format.escapeAttr === "function") {
      return KVC.format.escapeAttr(s);
    }
    return escHtml(s).replace(/"/g, "&quot;");
  }

  const SYMBOLS = {
    times: "×",
    div: "÷",
    cdot: "·",
    le: "≤",
    leq: "≤",
    ge: "≥",
    geq: "≥",
    ne: "≠",
    neq: "≠",
    in: "∈",
    land: "∧",
    Rightarrow: "⇒",
    to: "→",
    rightarrow: "→",
    approx: "≈",
    dots: "…",
    ldots: "…",
  };

  const OP_SYMBOLS = new Set([
    "times", "div", "cdot", "le", "leq", "ge", "geq", "ne", "neq",
    "in", "land", "Rightarrow", "to", "rightarrow", "approx",
  ]);

  const DELIMS = {
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    "|": "|",
    ".": "",
    "\\{": "{",
    "\\}": "}",
    "\\lfloor": "⌊",
    "\\rfloor": "⌋",
    "\\lceil": "⌈",
    "\\rceil": "⌉",
  };

  const TEXT_CMDS = new Set(["text", "mathrm", "mathbf", "operatorname"]);
  const BIG_OPS = { sum: "∑", max: "max", min: "min" };

  function tokenize(tex) {
    const s = String(tex || "");
    const tokens = [];
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
        i++;
        continue;
      }
      if (ch === "{" || ch === "}" || ch === "_" || ch === "^") {
        tokens.push({ type: ch, value: ch });
        i++;
        continue;
      }
      if (ch === "\\") {
        if (i + 1 >= s.length) {
          i++;
          continue;
        }
        const next = s[i + 1];
        if (next === "," || next === ":" || next === ";" || next === "!" || next === "{" || next === "}" || next === "%" || next === "_") {
          tokens.push({ type: "esc", value: "\\" + next });
          i += 2;
          continue;
        }
        let j = i + 1;
        while (j < s.length && /[A-Za-z]/.test(s[j])) j++;
        if (j > i + 1) {
          tokens.push({ type: "cmd", value: s.slice(i + 1, j) });
          i = j;
        } else {
          tokens.push({ type: "char", value: next });
          i += 2;
        }
        continue;
      }
      if (/[0-9]/.test(ch)) {
        let j = i;
        while (j < s.length && (/[0-9.]/.test(s[j]) || (s[j] === "," && j + 3 < s.length && /[0-9]{3}/.test(s.slice(j + 1, j + 4))))) {
          j++;
        }
        tokens.push({ type: "num", value: s.slice(i, j) });
        i = j;
        continue;
      }
      tokens.push({ type: "char", value: ch });
      i++;
    }
    return tokens;
  }

  function delimHtml(d, tall) {
    if (!d) return "";
    const cls = tall ? "m-delim m-tall" : "m-delim";
    return `<span class="${cls}">${escHtml(d)}</span>`;
  }

  function parseDelimiter(tokens, pos) {
    const t = tokens[pos];
    if (!t) return { delim: "", pos };
    if (t.type === "cmd") {
      const key = "\\" + t.value;
      if (key in DELIMS) return { delim: DELIMS[key], pos: pos + 1 };
    }
    if (t.type === "esc" && t.value in DELIMS) {
      return { delim: DELIMS[t.value], pos: pos + 1 };
    }
    if (t.type === "char" && t.value in DELIMS) {
      return { delim: DELIMS[t.value], pos: pos + 1 };
    }
    return { delim: t.value || "", pos: pos + 1 };
  }

  function parseTextArg(tokens, pos) {
    if (pos >= tokens.length) return { text: "", pos };
    if (tokens[pos].type !== "{") {
      return { text: tokens[pos].value || "", pos: pos + 1 };
    }
    let depth = 1;
    let p = pos + 1;
    const parts = [];
    while (p < tokens.length && depth > 0) {
      const tok = tokens[p];
      if (tok.type === "{") {
        depth++;
        parts.push("{");
      } else if (tok.type === "}") {
        depth--;
        if (depth > 0) parts.push("}");
      } else if (tok.type === "esc") {
        if (tok.value === "\\_") parts.push("_");
        else if (tok.value === "\\%") parts.push("%");
        else if (tok.value === "\\{" || tok.value === "\\}") parts.push(tok.value.slice(1));
        else parts.push(" ");
      } else if (tok.type === "cmd") {
        parts.push(SYMBOLS[tok.value] || tok.value);
      } else {
        parts.push(tok.value);
      }
      p++;
    }
    return { text: parts.join(""), pos: p };
  }

  function parseScriptArg(tokens, pos, ctx) {
    if (pos >= tokens.length) return { html: "", pos };
    if (tokens[pos].type === "{") {
      const inner = parseExpr(tokens, pos + 1, "}", ctx);
      return { html: inner.html, pos: inner.pos };
    }
    const atom = parseAtom(tokens, pos, ctx);
    return { html: atom.html, pos: atom.pos };
  }

  function parseAtom(tokens, pos, ctx) {
    if (pos >= tokens.length) return { html: "", pos };
    const t = tokens[pos];

    if (t.type === "{") {
      return parseExpr(tokens, pos + 1, "}", ctx);
    }

    if (t.type === "esc") {
      pos++;
      if (t.value === "\\," || t.value === "\\:" || t.value === "\\;") {
        return { html: '<span class="m-sp"></span>', pos };
      }
      if (t.value === "\\!") return { html: "", pos };
      if (t.value === "\\{" || t.value === "\\}") return { html: `<span class="m-delim">${escHtml(t.value.slice(1))}</span>`, pos };
      if (t.value === "\\%") return { html: "<span>%</span>", pos };
      if (t.value === "\\_") return { html: "<span>_</span>", pos };
      return { html: escHtml(t.value.slice(1)), pos };
    }

    if (t.type === "cmd") {
      const cmd = t.value;
      pos++;

      if (cmd === "frac" || cmd === "dfrac") {
        const num = parseScriptArg(tokens, pos, ctx);
        const den = parseScriptArg(tokens, num.pos, ctx);
        return {
          html: `<span class="m-frac"><span class="m-num">${num.html}</span><span class="m-den">${den.html}</span></span>`,
          pos: den.pos,
        };
      }

      if (cmd === "left") {
        const open = parseDelimiter(tokens, pos);
        const inner = parseExpr(tokens, open.pos, "right", ctx);
        const close = parseDelimiter(tokens, inner.pos);
        const tall = /m-frac|m-op-limits/.test(inner.html);
        return {
          html: `<span class="m-fence">${delimHtml(open.delim, tall)}<span class="m-fence-inner">${inner.html}</span>${delimHtml(close.delim, tall)}</span>`,
          pos: close.pos,
        };
      }

      if (TEXT_CMDS.has(cmd)) {
        const arg = parseTextArg(tokens, pos);
        const cls = cmd === "mathbf" ? "m-text m-bold" : "m-text";
        return { html: `<span class="${cls}">${escHtml(arg.text)}</span>`, pos: arg.pos };
      }

      if (cmd === "quad") {
        return { html: '<span class="m-quad"></span>', pos };
      }

      if (cmd in BIG_OPS) {
        const opSym = BIG_OPS[cmd];
        const isSum = cmd === "sum";
        let subHtml = null;
        let supHtml = null;
        while (pos < tokens.length && (tokens[pos].type === "_" || tokens[pos].type === "^")) {
          const kind = tokens[pos].type;
          const sc = parseScriptArg(tokens, pos + 1, ctx);
          pos = sc.pos;
          if (kind === "_") subHtml = sc.html;
          else supHtml = sc.html;
        }
        if (subHtml !== null || supHtml !== null) {
          if (ctx.display || isSum) {
            return {
              html: `<span class="m-op-limits">`
                + (supHtml !== null ? `<span class="m-op-over">${supHtml}</span>` : "")
                + `<span class="m-op-sym${isSum ? " m-sum" : " m-opword"}">${escHtml(opSym)}</span>`
                + (subHtml !== null ? `<span class="m-op-under">${subHtml}</span>` : "")
                + `</span>`,
              pos,
            };
          }
          let subSup = "";
          if (subHtml !== null) subSup += `<sub class="m-sub">${subHtml}</sub>`;
          if (supHtml !== null) subSup += `<sup class="m-sup">${supHtml}</sup>`;
          return { html: `<span class="m-opword">${escHtml(opSym)}</span>${subSup}`, pos };
        }
        return { html: `<span class="m-opword${isSum ? " m-sum" : ""}">${escHtml(opSym)}</span>`, pos };
      }

      const dKey = "\\" + cmd;
      if (dKey in DELIMS) {
        return { html: `<span class="m-delim">${escHtml(DELIMS[dKey])}</span>`, pos };
      }

      if (cmd in SYMBOLS) {
        const sym = SYMBOLS[cmd];
        if (OP_SYMBOLS.has(cmd)) {
          return { html: `<span class="m-op">${escHtml(sym)}</span>`, pos };
        }
        return { html: `<span>${escHtml(sym)}</span>`, pos };
      }

      return { html: `<span class="m-text">${escHtml(cmd)}</span>`, pos };
    }

    if (t.type === "num") {
      return { html: `<span class="m-num-lit">${escHtml(t.value)}</span>`, pos: pos + 1 };
    }

    if (t.type === "char") {
      const ch = t.value;
      pos++;
      if (ch === "-") return { html: '<span class="m-op">−</span>', pos };
      if (ch === "+" || ch === "=") return { html: `<span class="m-op">${escHtml(ch)}</span>`, pos };
      if (ch === "<") return { html: '<span class="m-op">&lt;</span>', pos };
      if (ch === ">") return { html: '<span class="m-op">&gt;</span>', pos };
      if (ch === ",") return { html: '<span class="m-punct">,</span>', pos };
      if (ch === ";") return { html: '<span class="m-punct">;</span>', pos };
      if (/[A-Za-z]/.test(ch)) {
        return { html: `<var class="m-var">${escHtml(ch)}</var>`, pos };
      }
      return { html: escHtml(ch), pos };
    }

    return { html: "", pos: pos + 1 };
  }

  function parseFactor(tokens, pos, ctx) {
    const base = parseAtom(tokens, pos, ctx);
    let p = base.pos;
    if (p < tokens.length && (tokens[p].type === "_" || tokens[p].type === "^") && !/m-op-limits/.test(base.html)) {
      let subHtml = null;
      let supHtml = null;
      while (p < tokens.length && (tokens[p].type === "_" || tokens[p].type === "^")) {
        const kind = tokens[p].type;
        const sc = parseScriptArg(tokens, p + 1, ctx);
        p = sc.pos;
        if (kind === "_") subHtml = sc.html;
        else supHtml = sc.html;
      }
      if (subHtml !== null && supHtml !== null) {
        return {
          html: `${base.html}<span class="m-subsup"><sup class="m-sup">${supHtml}</sup><sub class="m-sub">${subHtml}</sub></span>`,
          pos: p,
        };
      }
      if (subHtml !== null) return { html: `${base.html}<sub class="m-sub">${subHtml}</sub>`, pos: p };
      if (supHtml !== null) return { html: `${base.html}<sup class="m-sup">${supHtml}</sup>`, pos: p };
    }
    return { html: base.html, pos: p };
  }

  function parseExpr(tokens, pos, stopAt, ctx) {
    const out = [];
    let p = pos;
    while (p < tokens.length) {
      const t = tokens[p];
      if (stopAt === "}" && t.type === "}") {
        p++;
        break;
      }
      if (stopAt === "right" && t.type === "cmd" && t.value === "right") {
        p++;
        break;
      }
      const f = parseFactor(tokens, p, ctx);
      out.push(f.html);
      p = f.pos;
    }
    return { html: out.join(""), pos: p };
  }

  function render(tex, opts) {
    const display = Boolean(opts && opts.display);
    const src = String(tex || "");
    if (global.katex && typeof global.katex.renderToString === "function") {
      try {
        const html = global.katex.renderToString(src, { throwOnError: false, displayMode: display });
        return `<span class="kvc-math${display ? " kvc-math-block" : ""}" data-tex="${escAttr(src)}">${html}</span>`;
      } catch (_e) { /* fall through to built-in renderer */ }
    }
    const tokens = tokenize(src);
    const parsed = parseExpr(tokens, 0, null, { display });
    return `<span class="kvc-math${display ? " kvc-math-block" : ""}" data-tex="${escAttr(src)}">${parsed.html}</span>`;
  }

  function renderBlock(tex) {
    return `<div class="kvc-math-line">${render(tex, { display: true })}</div>`;
  }

  KVC.latex = { render, renderBlock };
})(globalThis);
