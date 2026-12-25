/* util.js — 移植基础件:Python 语义的 round(半偶)/cdiv/dict.get/百分比格式化。
   对应 Python: -(-a//b)、round(x, d)、dict.get(k, default)、f"{x:.0%}"。
   零 DOM 依赖;Node 可 require。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});

  /** Ceiling division,Python `-(-a // b)` 的浮点安全对译。
   *  不得写 Math.ceil(a/b):浮点商 15769.6/128 可能舍入跨过整数界。 */
  function cdiv(a, b) {
    if (!b) return 0;
    return -Math.floor(-a / b);
  }

  /** Python `round(x, d)` 等价(IEEE 754 double 的精确十进制展开做半偶舍入)。
   *  实现:toFixed(20) 取正确舍入的 20 位小数展开,在其上做字符串级 half-even。
   *  双方同为 double 且运算顺序一致时位级等价。 */
  function roundN(x, d) {
    if (!isFinite(x)) return x;
    d = Math.trunc(d);
    if (d < 0) d = 0;
    const neg = x < 0 || Object.is(x, -0);
    const ax = Math.abs(x);
    if (ax >= 1e21) return x; // 域外(本工程最大 ~3.4e11)
    const s = ax.toFixed(20);
    const dot = s.indexOf(".");
    const ip = s.slice(0, dot);
    const fp = s.slice(dot + 1);
    if (d >= 20) return neg ? -ax : ax;
    const keep = fp.slice(0, d);
    const first = fp.charAt(d);
    const rest = fp.slice(d + 1);
    const restNonZero = /[1-9]/.test(rest);
    let bump = false;
    if (first > "5" || (first === "5" && restNonZero)) {
      bump = true;
    } else if (first === "5") {
      // 精确 tie(20 位展开内无尾数)→ 半偶
      const lastKept = d > 0 ? keep.charAt(d - 1) : ip.charAt(ip.length - 1);
      bump = (parseInt(lastKept, 10) & 1) === 1;
    }
    // base = 整数部分×10^d + 保留小数位(整数运算,避免中间浮点误差)
    let base = parseInt(ip, 10) * Math.pow(10, d);
    if (d > 0 && keep) base += parseInt(keep, 10);
    if (bump) base += 1;
    const out = base / Math.pow(10, d);
    return neg ? -out : out;
  }

  /** Python `dict.get(k, default)`:仅键缺失时用 default;键存在值为 null 原样返回。
   *  禁用 `obj[k] ?? fb`(会把显式 null 也替换)。 */
  function dget(obj, k, fb) {
    if (obj == null) return fb;
    return k in obj ? obj[k] : fb;
  }

  /** Python `f"{x:.0%}"` / `f"{x:.{d}%}"`:×100 后 half-even 保留 d 位(默认 0)。 */
  function fmtPct(x, d) {
    if (d === undefined) d = 0;
    const v = roundN(x * 100, d);
    let s = String(v);
    if (d > 0) {
      const neg = s.startsWith("-");
      let digits = neg ? s.slice(1) : s;
      const hasDot = digits.indexOf(".");
      if (hasDot < 0) digits = digits + "." + "0".repeat(d);
      else digits = digits.padEnd(hasDot + 1 + d, "0");
      s = (neg ? "-" : "") + digits;
    }
    return s + "%";
  }

  /** 安全数字解析:仅有限数字返回 Number,null/undefined/""/NaN/Infinity 返回 null。 */
  function numOrNull(v) {
    if (v === null || v === undefined || v === "") return null;
    const x = Number(v);
    return Number.isFinite(x) ? x : null;
  }

  /** 剥离外层 { config: {...} } 包装。 */
  function unwrapConfig(cfg) {
    if (cfg && typeof cfg === "object" && "config" in cfg
        && typeof cfg.config === "object" && cfg.config !== null) {
      return cfg.config;
    }
    return cfg;
  }

  /** 提取拍平后的文本/LLM 配置(展开 config 及 text_config/llm_config/language_config 嵌套)。 */
  function innerConfig(cfg) {
    if (!cfg || typeof cfg !== "object") return {};
    let inner = unwrapConfig(cfg);
    for (const nest of ["text_config", "llm_config", "language_config"]) {
      if (inner && typeof inner[nest] === "object" && inner[nest] !== null) {
        inner = inner[nest];
        break;
      }
    }
    return (inner && typeof inner === "object") ? inner : {};
  }

  /** 统一 MoE 判定(兼容仅带 num_experts/n_routed_experts 或仅带 num_experts_per_tok/moe_intermediate_size 的模型配置)。 */
  function isMoeConfig(cfg) {
    const inner = innerConfig(cfg);
    return Number(
      dget(inner, "num_local_experts", null)
      || dget(inner, "n_routed_experts", null)
      || dget(inner, "num_experts", null)
      || dget(inner, "moe_num_experts", null)
      || dget(inner, "num_experts_per_tok", null)
      || dget(inner, "moe_topk", null)
      || dget(inner, "num_experts_per_token", null)
      || dget(inner, "moe_top_k", null)
      || dget(inner, "moe_intermediate_size", null)
      || 0,
    ) > 0;
  }

  KVC.util = { cdiv, roundN, dget, fmtPct, numOrNull, unwrapConfig, innerConfig, isMoeConfig };
})(globalThis);
