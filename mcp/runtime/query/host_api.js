/* host_api.js — Host 侧 api_statistic.csv 查询。
 * 与设备侧同一套卡（label / rank / key）。挂载 Profiling 时把文件留在浏览器，
 * 第一次查询再解析。没有这份缓存时请重新挂载同一目录。
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.hostApi = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var MAX_BYTES = 24 * 1024;
  var TOP_MAX = 50;
  var FILE_NAME = 'api_statistic.csv';
  var bound = null;
  var g = typeof globalThis !== 'undefined' ? globalThis
        : typeof window !== 'undefined' ? window
        : typeof self !== 'undefined' ? self : this;

  function bind(fnOrObj) { bound = fnOrObj; }
  function stateOf(explicit) {
    if (explicit) return explicit;
    if (!bound) return {};
    if (typeof bound === 'function') return bound() || {};
    if (bound.getState) return bound.getState() || {};
    return bound;
  }
  function csvApi() {
    return (g.PA && g.PA.csv) || null;
  }
  function prof() {
    return g.PA && g.PA.profiling;
  }
  function us(v) {
    if (v == null || !(v >= 0)) return null;
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 's';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'ms';
    return Math.round(v) + 'us';
  }
  function numOf(v) {
    var csv = csvApi();
    if (csv && csv.num) return csv.num(v);
    var n = parseFloat(String(v == null ? '' : v).trim());
    return n === n ? n : null;
  }
  function clip(obj) {
    var s = JSON.stringify(obj);
    if (s.length <= MAX_BYTES) return obj;
    if (obj.ops && obj.ops.length > 3) {
      var n = obj.ops.length;
      while (s.length > MAX_BYTES && obj.ops.length > 3) {
        obj.ops.pop();
        obj.truncated = true;
        obj.omitted = n - obj.ops.length;
        s = JSON.stringify(obj);
      }
    }
    if (s.length > MAX_BYTES) return { error: '结果过大，请缩小查询范围', bytes: s.length };
    return obj;
  }
  function headerIndex(header) {
    var idx = {};
    (header || []).forEach(function (name, i) {
      idx[String(name || '').trim().toLowerCase()] = i;
    });
    return idx;
  }
  function col(idx, names) {
    for (var i = 0; i < names.length; i++) {
      if (idx[names[i]] != null) return idx[names[i]];
    }
    return -1;
  }

  /** 解析 api_statistic.csv 文本。返回 { rows } 或 { error }。 */
  function parseText(text) {
    var csv = csvApi();
    if (!csv || !csv.parseCsvText) return { error: 'CSV 模块未加载。' };
    var table = csv.parseCsvText(String(text || ''));
    if (!table || table.length < 2) return { error: 'api_statistic.csv 是空的。' };
    var idx = headerIndex(table[0]);
    var iName = col(idx, ['api name', 'name']);
    var iTime = col(idx, ['time(us)', 'time']);
    var iCount = col(idx, ['count']);
    if (iName < 0 || iTime < 0) return { error: 'api_statistic.csv 缺少 API Name 或 Time(us) 列。' };
    var iLevel = col(idx, ['level']);
    var iDev = col(idx, ['device_id', 'device id']);
    var iAvg = col(idx, ['avg(us)', 'avg']);
    var iMin = col(idx, ['min(us)', 'min']);
    var iMax = col(idx, ['max(us)', 'max']);
    var rows = [];
    for (var r = 1; r < table.length; r++) {
      var line = table[r];
      if (!line) continue;
      var name = line[iName] != null ? String(line[iName]).trim() : '';
      if (!name) continue;
      var timeUs = numOf(line[iTime]);
      if (timeUs == null) continue;
      rows.push({
        name: name,
        level: iLevel >= 0 && line[iLevel] != null ? String(line[iLevel]).trim() : '',
        device: iDev >= 0 && line[iDev] != null ? String(line[iDev]).trim() : 'host',
        timeUs: timeUs,
        count: iCount >= 0 ? (numOf(line[iCount]) || 0) : 0,
        avgUs: iAvg >= 0 ? numOf(line[iAvg]) : null,
        minUs: iMin >= 0 ? numOf(line[iMin]) : null,
        maxUs: iMax >= 0 ? numOf(line[iMax]) : null
      });
    }
    rows.sort(function (a, b) { return b.timeUs - a.timeUs || b.count - a.count; });
    return { rows: rows, file: FILE_NAME };
  }

  function apisGet(st, key) {
    var apis = st && st.apis;
    if (!apis || key == null) return null;
    return typeof apis.get === 'function' ? apis.get(key) : apis[key];
  }
  function cardOf(st, spec) {
    var p = prof();
    if (!p || !p.resolveCard) return { error: '卡列表还没就绪。' };
    if (spec == null || String(spec).trim() === '') {
      var key = st.sel && st.sel.rk;
      if (!key && st.rec && st.rec.ranks && st.rec.ranks[0]) key = st.rec.ranks[0].key;
      if (!key) return { error: '请指定卡。' };
      return p.resolveCard(st, key);
    }
    return p.resolveCard(st, spec);
  }
  function packRow(row) {
    return {
      name: row.name,
      level: row.level,
      count: row.count,
      durTotal: us(row.timeUs),
      durUs: row.timeUs,
      avg: row.avgUs != null ? us(row.avgUs) : null,
      avgUs: row.avgUs,
      min: row.minUs != null ? us(row.minUs) : null,
      max: row.maxUs != null ? us(row.maxUs) : null
    };
  }
  function cardMeta(card) {
    return {
      card: card.label,
      cardKey: card.key,
      pp: card.pp,
      tp: card.tp,
      ep: card.ep,
      source: FILE_NAME
    };
  }
  function rowsOf(st, card) {
    var bag = apisGet(st, card.key);
    if (!bag || !bag.rows) {
      return {
        error: (bag && bag.error) || '这次挂载没有 api_statistic.csv。请在工作台重新挂载同一 Profiling 目录后再查 Host 接口。',
        card: card.label,
        cardKey: card.key
      };
    }
    return { rows: bag.rows };
  }
  function filterRows(rows, q, level) {
    var ft = q ? String(q).trim().toLowerCase() : '';
    var lv = level ? String(level).trim().toLowerCase() : '';
    return (rows || []).filter(function (row) {
      if (lv && String(row.level || '').toLowerCase() !== lv) return false;
      if (!ft) return true;
      return String(row.name || '').toLowerCase().indexOf(ft) >= 0
        || String(row.level || '').toLowerCase().indexOf(ft) >= 0;
    });
  }
  function packList(rows, topN) {
    var n = Math.min(Math.max(+topN || 20, 1), TOP_MAX);
    var total = 0;
    rows.forEach(function (row) { total += row.timeUs || 0; });
    return {
      n: rows.length,
      totalUs: total,
      totalDur: us(total),
      ops: rows.slice(0, n).map(packRow)
    };
  }

  function get_host_apis(args, stIn) {
    args = args || {};
    var st = stateOf(stIn);
    if (!st.rec) return { error: '尚未打开数据集，请先导入 Profiling。' };
    var card = cardOf(st, args.card);
    if (!card || card.error) return card || { error: '请指定卡。' };
    var got = rowsOf(st, card);
    if (got.error) return got;
    var rows = filterRows(got.rows, '', args.level);
    var out = packList(rows, args.topN);
    var meta = cardMeta(card);
    Object.keys(meta).forEach(function (k) { out[k] = meta[k]; });
    if (args.level) out.level = String(args.level);
    return clip(out);
  }

  function search_host_apis(args, stIn) {
    args = args || {};
    var q = String(args.q || args.name || '').trim();
    if (!q) return { error: '请提供 q（API 名子串）。' };
    var st = stateOf(stIn);
    if (!st.rec) return { error: '尚未打开数据集，请先导入 Profiling。' };
    var card = cardOf(st, args.card);
    if (!card || card.error) return card || { error: '请指定卡。' };
    var got = rowsOf(st, card);
    if (got.error) return got;
    var rows = filterRows(got.rows, q, args.level);
    var out = packList(rows, args.topN || 20);
    out.q = q;
    var meta = cardMeta(card);
    Object.keys(meta).forEach(function (k) { out[k] = meta[k]; });
    return clip(out);
  }

  function specsOf(st, args) {
    var specs = [];
    if (args.cards && args.cards.length) specs = args.cards.slice(0, 8);
    else {
      if (args.a) specs.push(args.a);
      if (args.b) specs.push(args.b);
    }
    if (!specs.length) {
      var p = prof();
      var listed = p && p.list_cards ? p.list_cards({}, st) : null;
      ((listed && listed.cards) || []).forEach(function (c) {
        if (c && !c.err && specs.length < 8) specs.push(c.key);
      });
    }
    return specs.slice(0, 8);
  }

  function compare_host_apis(args, stIn) {
    args = args || {};
    var st = stateOf(stIn);
    if (!st.rec) return { error: '尚未打开数据集，请先导入 Profiling。' };
    var q = String(args.q || args.name || '').trim();
    var specs = specsOf(st, args);
    if (!specs.length) return { error: '当前数据集没有卡列表。' };
    var items = [];
    specs.forEach(function (spec) {
      var card = cardOf(st, spec);
      if (!card || card.error) {
        items.push({ card: String(spec), error: (card && card.error) || '无法解析卡', candidates: card && card.candidates });
        return;
      }
      var got = rowsOf(st, card);
      if (got.error) {
        items.push({ card: card.label, cardKey: card.key, pp: card.pp, error: got.error });
        return;
      }
      var rows = filterRows(got.rows, q, args.level);
      var packed = packList(rows, args.topN || 5);
      items.push({
        card: card.label,
        cardKey: card.key,
        pp: card.pp,
        tp: card.tp,
        ep: card.ep,
        totalDur: packed.totalDur,
        totalUs: packed.totalUs,
        n: packed.n,
        top: packed.ops
      });
    });
    return clip({ q: q || null, source: FILE_NAME, n: items.length, cards: items });
  }

  function withState(st) {
    return {
      get_host_apis: function (a) { return get_host_apis(a, st); },
      search_host_apis: function (a) { return search_host_apis(a, st); },
      compare_host_apis: function (a) { return compare_host_apis(a, st); }
    };
  }

  return {
    bind: bind,
    withState: withState,
    parseText: parseText,
    FILE_NAME: FILE_NAME,
    get_host_apis: get_host_apis,
    search_host_apis: search_host_apis,
    compare_host_apis: compare_host_apis
  };
});
