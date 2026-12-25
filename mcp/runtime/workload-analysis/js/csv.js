/* csv.js — RFC4180 稳健 CSV 解析 + 数值读取 + 列名别名映射
 * 双挂载：window.PA.csv / Node PA.csv
 *
 * 实测真实数据特征（kernel_details.csv）：
 *  - 数值字段带尾随制表符/空格（如 "1787644428925843.330 \t"）→ num() 必 trim
 *  - N/A、NA、空字符串表示缺值 → num() 返回 null
 *  - 引号字段内含逗号与 "" 双写转义（Input Shapes 等列）
 *  - 表头跨工具链版本有差异（Step Id / Model ID、Block Dim / Block Num 等）→ 列别名映射 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.csv = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var NA_RE = /^(N\/?A|na|nan|null|none|-)$/i;

  /** 数值读取：trim(\t/空格) → N/A/null 处理 → parseFloat */
  function num(v) {
    if (v === null || v === undefined) return null;
    if (typeof v === 'number') return isFinite(v) ? v : null;
    var t = String(v).trim();
    if (t === '' || NA_RE.test(t)) return null;
    var x = parseFloat(t);
    return isNaN(x) ? null : x;
  }

  /** 布尔读取（HF32 Eligible / OP State 等），返回 true/false/null */
  function bool(v) {
    if (v === null || v === undefined) return null;
    var t = String(v).trim().toLowerCase();
    if (t === 'yes' || t === 'true' || t === '1' || t === 'y') return true;
    if (t === 'no' || t === 'false' || t === '0' || t === 'n' || t === 'n/a' || t === 'na') return false;
    return null;
  }

  /** 稳健 CSV 解析。返回 rows[][]（含表头行）；引号行走状态机，无引号行走快速路径 */
  function parseCsvText(text) {
    if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1); // 去 BOM
    var rows = [];
    // 快速路径：全文无引号
    if (text.indexOf('"') < 0) {
      var lines = text.split(/\r\n|\r|\n/);
      for (var li = 0; li < lines.length; li++) {
        var line = lines[li];
        if (line === '') continue;
        rows.push(line.split(','));
      }
      return rows;
    }
    // 慢路径：状态机
    var cur = [], field = '', inQ = false, n = text.length;
    for (var i = 0; i < n; i++) {
      var c = text[i];
      if (inQ) {
        if (c === '"') {
          if (i + 1 < n && text[i + 1] === '"') { field += '"'; i++; }
          else { inQ = false; }
        } else {
          field += c;
        }
      } else {
        if (c === '"') { inQ = true; }
        else if (c === ',') { cur.push(field); field = ''; }
        else if (c === '\n') { cur.push(field); if (cur.length > 1 || cur[0] !== '') rows.push(cur); cur = []; field = ''; }
        else if (c === '\r') {
          cur.push(field);
          if (cur.length > 1 || cur[0] !== '') rows.push(cur);
          cur = []; field = '';
          if (i + 1 < n && text[i + 1] === '\n') i++;
        }
        else { field += c; }
      }
    }
    if (field !== '' || cur.length > 0) { cur.push(field); rows.push(cur); }
    return rows;
  }

  /** 从原始文本中切掉 BOM（供分块解析对首个分块使用） */
  function stripBom(text) {
    return text.charCodeAt(0) === 0xFEFF ? text.slice(1) : text;
  }

  function normHeader(s) {
    return String(s).toLowerCase().replace(/[^a-z0-9]/g, '');
  }

  /**
   * 表头别名映射构建。
   * wanted: {canonicalKey: {exact: [列名...], fuzzy: 子串}} 顺序即优先级：
   *   exact 精确相等 → fuzzy 子串包含（不区分大小写，已 norm 后比较子串）。
   * 返回 { names, get(row,key), has(key), keys:Set, index:{key:col} }
   */
  function buildHeaderMap(headers, wanted) {
    var names = headers.map(function (h) { return String(h); });
    var normed = names.map(normHeader);
    var index = {}; // key -> col
    var keyOf = {};
    var order = [];
    var unknownKeys = 0;
    if (wanted) {
      // 先精确
      Object.keys(wanted).forEach(function (k) {
        var w = wanted[k];
        var ex = (w.exact || []).slice();
        for (var ci = 0; ci < names.length && ex.length; ci++) {
          if (ex.indexOf(names[ci]) >= 0 && keyOf[ci] === undefined) { bind(ci, k); ex.splice(ex.indexOf(names[ci]), 1); }
        }
      });
      // 再 fuzzy
      Object.keys(wanted).forEach(function (k) {
        if (index[k] !== undefined) return;
        var w = wanted[k];
        if (!w.fuzzy) return;
        var fz = normHeader(w.fuzzy);
        if (!fz) return;
        for (var ci = 0; ci < normed.length; ci++) {
          if (keyOf[ci] === undefined && normed[ci].indexOf(fz) >= 0) { bind(ci, k); break; }
        }
      });
    }
    function bind(ci, k) {
      index[k] = ci;
      keyOf[ci] = k;
      order.push(k);
    }
    // 计算哪些列没有任何 key（含 wanted 无定义时的全部列）
    var unkeyed = [];
    for (var ci2 = 0; ci2 < normed.length; ci2++) if (keyOf[ci2] === undefined) unkeyed.push(ci2);

    return {
      names: names,
      normed: normed,
      index: index,
      get: function (row, key) { var ci = index[key]; return ci === undefined ? undefined : row[ci]; },
      getTrim: function (row, key) { var ci = index[key]; return ci === undefined ? undefined : (row[ci] == null ? null : String(row[ci]).trim()); },
      has: function (key) { return index[key] !== undefined; },
      keys: Object.keys(index),
      unkeyed: unkeyed,
      order: order
    };
  }

  /** 便捷：给定表头行 + wanted 定义，直接得到 HeaderMap */
  function headerMap(headers, wanted) {
    return buildHeaderMap(headers, wanted);
  }

  return {
    num: num,
    bool: bool,
    parseCsvText: parseCsvText,
    stripBom: stripBom,
    normHeader: normHeader,
    buildHeaderMap: buildHeaderMap,
    headerMap: headerMap
  };
});
