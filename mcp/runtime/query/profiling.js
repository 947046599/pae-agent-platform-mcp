/* profiling.js — Profiling 查询源（热算子 / 模块拆分 / chunk 对比）。
 * 查询层文件。本窗 PA.profiling；无总线时 PA.query 仍是这份 API（file:// 与单测）。
 * 壳上已有 PA.query.register 时不得覆盖总线，只 register('profiling')。
 * 不读磁盘、不上传。bind() 注入当前 vm/sel；也可对 withState(st) 直接调用。
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.profiling = api;
  if (root.PA.query && typeof root.PA.query.register === 'function') {
    root.PA.query.register('profiling', api);
  } else {
    root.PA.query = api;
  }
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
  try {
    if (typeof window !== 'undefined' && window.parent && window.parent !== window) {
      var bus = window.parent.PA && window.parent.PA.query;
      // 壳上 host 已经 register 并 bind 了当前数据集；iframe 再注册会换成未打开数据的副本，chunk 查询变空。
      if (bus && typeof bus.register === 'function' && !(typeof bus.has === 'function' && bus.has('profiling'))) {
        bus.register('profiling', api);
      }
    }
  } catch (e) { /* 独立打开或宿主尚未加载 */ }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var MAX_BYTES = 24 * 1024;
  var HOT_MAX = 50;
  var bound = null;
  var g = typeof globalThis !== 'undefined' ? globalThis
        : typeof window !== 'undefined' ? window
        : typeof self !== 'undefined' ? self : this;

  var MOD_DEFS = [
    { key: 'SWA', label: 'SWA 注意' },
    { key: 'C4A', label: 'C4A 注意' },
    { key: 'C128A', label: 'C128A 注意' },
    { key: 'Dense', label: 'Dense 层' },
    { key: 'DSA', label: 'DSA 注意' },
    { key: 'SFA', label: 'SFA 注意' },
    { key: 'LA', label: 'LA 线性注意' },
    { key: 'FA', label: 'FA 全注意' },
    { key: 'SA', label: 'SA 稀疏注意' },
    { key: 'attn?', label: '注意(未知)' },
    { key: 'MoE', label: 'MoE 阶段' },
    { key: 'FFN', label: 'FFN 阶段' },
    { key: 'gap', label: '窗间/未归属' },
    { key: 'pre', label: '前处理' },
    { key: 'post', label: '后处理' }
  ];

  function nodeMod(name) {
    if (typeof module === 'undefined' || !module.exports) return null;
    try { return require('../workload-analysis/js/' + name); } catch (e) { return null; }
  }
  function statsApi() {
    return nodeMod('stats.js') || (g.PA && g.PA.stats);
  }
  function csvApi() {
    return nodeMod('csv.js') || (g.PA && g.PA.csv);
  }

  function bind(fnOrObj) { bound = fnOrObj; }

  function stateOf(explicit) {
    if (explicit) return explicit;
    if (!bound) return {};
    if (typeof bound === 'function') return bound() || {};
    if (bound.getState) return bound.getState() || {};
    return bound;
  }

  function needRec(st) {
    if (!st || !st.rec) return { error: '尚未打开数据集，请先导入 Profiling。' };
    return null;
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
    if (obj.chunks && obj.chunks.length > 3) {
      var nc = obj.chunks.length;
      while (s.length > MAX_BYTES && obj.chunks.length > 3) {
        obj.chunks.pop();
        obj.truncated = true;
        obj.chunksOmitted = nc - obj.chunks.length;
        s = JSON.stringify(obj);
      }
    }
    if (s.length > MAX_BYTES) {
      return { error: '结果过大，请缩小查询范围', bytes: s.length };
    }
    return obj;
  }

  function us(v) {
    if (v == null || !(v >= 0)) return null;
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 's';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'ms';
    return Math.round(v) + 'us';
  }

  function modList(mu, mn) {
    var out = [];
    Object.keys(mu || {}).forEach(function (key) {
      if (!(mu[key] > 0)) return;
      var def = null;
      for (var i = 0; i < MOD_DEFS.length; i++) if (MOD_DEFS[i].key === key) { def = MOD_DEFS[i]; break; }
      out.push({ key: key, label: def ? def.label : key, us: mu[key], dur: us(mu[key]), n: (mn && mn[key]) || 0 });
    });
    out.sort(function (a, b) { return b.us - a.us; });
    var total = 0;
    out.forEach(function (m) { total += m.us; });
    out.forEach(function (m) {
      m.pct = total > 0 ? +(m.us / total * 100).toFixed(1) : 0;
    });
    return { totalUs: total, total: us(total), items: out };
  }

  function meanOf(a) {
    if (!a.length) return null;
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i];
    return s / a.length;
  }
  function medianOf(a) {
    if (!a.length) return null;
    var b = a.slice().sort(function (x, y) { return x - y; });
    var m = Math.floor(b.length / 2);
    return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
  }
  function aggPhase(usList) {
    var total = 0;
    for (var i = 0; i < usList.length; i++) total += usList[i];
    return {
      n: usList.length,
      totalUs: usList.length ? Math.round(total) : 0,
      meanUs: usList.length ? Math.round(meanOf(usList)) : null,
      medianUs: usList.length ? Math.round(medianOf(usList)) : null,
      mean: usList.length ? us(meanOf(usList)) : null,
      median: usList.length ? us(medianOf(usList)) : null
    };
  }

  function datasetApi() {
    return nodeMod('dataset.js') || (g.PA && g.PA.dataset);
  }
  function segGet(segs, key) {
    if (!segs || key == null) return null;
    return typeof segs.get === 'function' ? segs.get(key) : segs[key];
  }
  var COMM_RE = /hcom_|Hccl|allReduce|allGather|alltoall|reduceScatter|all_reduce|all_gather/i;
  function cardLabel(dir, rank) {
    var mx = /^dp(\d+)_pp(\d+)_tp(\d+)_dcp(\d+)_ep(\d+)_rank(\d+)_/.exec(dir || '');
    if (mx) return 'tp' + mx[3] + '·ep' + mx[5] + '·rank' + mx[6];
    var pid = /_(\d{3,})_(\d{10,})/.exec(dir || '');
    if (pid) return 'proc' + pid[1];
    if (rank && (rank.rn || rank.tp || rank.ep || rank.pp)) {
      return 'pp' + (rank.pp || 0) + '·tp' + (rank.tp || 0) + '·ep' + (rank.ep || 0) + '·rank' + (rank.rn || 0);
    }
    return dir || '?';
  }
  function stageOfKey(rec, key) {
    var stages = (rec && rec.stages) || [];
    var i, j, k, t, ranks, alts;
    for (i = 0; i < stages.length; i++) {
      if (stages[i].repKey === key) return stages[i];
      alts = stages[i].altKeys || [];
      for (j = 0; j < alts.length; j++) if (alts[j].key === key) return stages[i];
    }
    ranks = (rec && rec.ranks) || [];
    for (k = 0; k < ranks.length; k++) {
      if (ranks[k].key !== key) continue;
      for (t = 0; t < stages.length; t++) if (stages[t].pp === ranks[k].pp) return stages[t];
    }
    return null;
  }
  function cardsOf(st) {
    var rec = st && st.rec;
    if (!rec || !rec.ranks) return [];
    var reps = {};
    var commStage = {};
    (rec.stages || []).forEach(function (s) {
      if (s.repKey) reps[s.repKey] = true;
      if (s.commOnly) commStage[s.pp] = true;
    });
    if (!Object.keys(reps).length && rec.ranks[0]) reps[rec.ranks[0].key] = true;
    return rec.ranks.map(function (r) {
      var seg = segGet(st.segs, r.key);
      return {
        key: r.key,
        dir: r.dir || '',
        label: cardLabel(r.dir, r),
        dp: r.dp || 0,
        pp: r.pp || 0,
        tp: r.tp || 0,
        dcp: r.dcp || 0,
        ep: r.ep || 0,
        rn: r.rn || 0,
        representative: !!reps[r.key],
        commOnly: !!commStage[r.pp],
        err: r.err || null,
        loaded: !!(seg && seg.rows && seg.rows.length > 1)
      };
    });
  }
  function cardOfKey(st, key) {
    var cards = cardsOf(st);
    for (var i = 0; i < cards.length; i++) if (cards[i].key === key) return cards[i];
    return null;
  }
  function resolveCard(st, spec) {
    if (spec == null || String(spec).trim() === '') return null;
    var text = String(spec).trim();
    var cards = cardsOf(st);
    if (!cards.length) return { error: '当前数据集没有卡列表。' };
    var low = text.toLowerCase();
    var exact = cards.filter(function (c) {
      return c.key === text || c.dir === text || c.label === text
        || c.label.toLowerCase() === low || (c.dir && c.dir.toLowerCase() === low);
    });
    if (exact.length === 1) return exact[0];
    if (exact.length > 1) {
      return { error: '卡名不唯一', candidates: exact.map(function (c) { return c.label; }) };
    }
    var hit = cards.filter(function (c) {
      var blob = (c.key + ' ' + (c.dir || '') + ' ' + c.label).toLowerCase();
      return blob.indexOf(low) >= 0;
    });
    if (hit.length === 1) return hit[0];
    if (!hit.length) {
      return { error: '没有这张卡：' + text, cards: cards.map(function (c) { return c.label; }) };
    }
    return { error: '多张卡都匹配「' + text + '」', candidates: hit.map(function (c) { return c.label; }) };
  }
  function stateForCard(st, spec) {
    var card = resolveCard(st, spec);
    if (!card) return st;
    if (card.error) return card;
    if (card.err) return { error: '该卡解析失败：' + card.err, card: card.label };
    return {
      rec: st.rec,
      segs: st.segs,
      sem: st.sem,
      sel: { rk: card.key, kind: 'file' },
      label: card.label,
      profile: null,
      cardKey: card.key
    };
  }
  function openCard(st, args) {
    return stateForCard(st, args && args.card);
  }
  function annotateCard(st, out) {
    if (!out || out.error) return out;
    var key = st.cardKey || (st.sel && st.sel.rk) || null;
    var card = key ? cardOfKey(st, key) : null;
    if (card) {
      out.card = card.label;
      out.cardKey = card.key;
    } else if (key) out.cardKey = key;
    return out;
  }
  function modelPassIdx(seg) {
    var out = [];
    if (!seg || !seg.passes) return out;
    for (var i = 0; i < seg.passes.length; i++) {
      if (seg.passes[i] && !seg.passes[i].sampling) out.push(i);
    }
    return out;
  }

  var ARGMAX_RE = /ArgMaxV2|(?:^|_)ArgMax(?:_|$)/i;
  var ARGMAX_SKIP_RE = /Cast/i;

  function collectArgMax(seg) {
    var out = [];
    var csv = csvApi();
    var map = seg && seg.map;
    var rows = seg && seg.rows;
    if (!csv || !map || !rows || !map.has || !map.has('name')) return out;
    var minStart = seg.minStart || 0;
    var i, row, name, start, dur;
    for (i = 1; i < rows.length; i++) {
      row = rows[i];
      if (!row) continue;
      name = map.getTrim ? map.getTrim(row, 'name') : map.get(row, 'name');
      if (!name || !ARGMAX_RE.test(name) || ARGMAX_SKIP_RE.test(name)) continue;
      start = csv.num(map.get(row, 'start'));
      dur = csv.num(map.get(row, 'dur'));
      if (start == null) continue;
      out.push({ s: start - minStart, d: dur > 0 ? dur : 0 });
    }
    out.sort(function (a, b) { return a.s - b.s; });
    return out;
  }

  /** 无层窗 / 无 slot_mapping 时，用 ArgMax 把一次前向切成一步。 */
  function syntheticArgMaxPasses(seg) {
    var ev = collectArgMax(seg);
    if (ev.length < 2) return [];
    var passes = [];
    var i, s, e, p;
    for (i = 0; i < ev.length; i++) {
      s = i === 0 ? 0 : ev[i - 1].s + ev[i - 1].d;
      e = ev[i].s + ev[i].d;
      if (!(e > s)) e = s + Math.max(ev[i].d, 1);
      passes.push({
        k: i, s: s, e: e, d: e - s, nWin: 1, sampling: false, phase: null, synthetic: 'argmax'
      });
    }
    var ds = passes.map(function (x) { return x.d; }).sort(function (a, b) { return a - b; });
    var med = ds[Math.floor(ds.length / 2)] || 0;
    if (med > 0 && passes[0].d > med * 2) passes[0].phase = 'prefill';
    for (i = 0; i < passes.length; i++) {
      p = passes[i];
      if (p.phase) continue;
      if (i > 0 && passes[0].phase === 'prefill') p.phase = 'decode';
      else if (med > 0 && p.d < med * 0.5) p.phase = 'decode';
    }
    return passes;
  }

  function cardPasses(seg) {
    var mpis = modelPassIdx(seg);
    if (mpis.length) {
      return {
        metric: 'passDur',
        items: mpis.map(function (pi) { return seg.passes[pi]; }).filter(Boolean)
      };
    }
    var syn = syntheticArgMaxPasses(seg);
    if (syn.length) return { metric: 'argmaxStep', items: syn };
    return { metric: null, items: [] };
  }
  function layerType(model, j) {
    if (model && model._expanded && model._expanded[j]) return model._expanded[j].type;
    return null;
  }
  function isFfnHalf(w) {
    return !!(w && w.kind === 'moe' && w.ffn && !w.moe);
  }
  function windowKey(model, gj, w, order) {
    if (w && w.kind === 'moe') return isFfnHalf(w) ? 'FFN' : 'MoE';
    var ty = layerType(model, gj);
    if (w && w.kind === 'attn') return ty || 'attn?';
    if (!w || !model) return 'attn?';
    return ty ? (order === 1 ? 'MoE' : ty) : 'attn?';
  }
  function busyOn(seg, wins) {
    var per = [], i;
    var csv = csvApi();
    for (i = 0; i < wins.length; i++) per.push(0);
    if (!seg || !seg.rows || seg.rows.length < 2 || !wins.length || !seg.map || !csv) return per;
    var map = seg.map, minStart = seg.minStart || 0, n = wins.length, idx = 0;
    for (i = 1; i < seg.rows.length; i++) {
      var row = seg.rows[i];
      if (!row || typeof map.get !== 'function') continue;
      var v = csv.num(map.get(row, 'start'));
      if (v === null) continue;
      var s = v - minStart;
      var dur = csv.num(map.get(row, 'dur'));
      if (dur === null || dur <= 0) continue;
      while (idx > 0 && idx < n && s < wins[idx].s) idx--;
      while (idx < n && s >= wins[idx].e) idx++;
      if (idx < n && s >= wins[idx].s) per[idx] += dur;
    }
    return per;
  }
  function addBucket(mu, mn, key, dur, cnt) {
    if (!(dur > 0)) return;
    if (!(key in mu)) { mu[key] = 0; mn[key] = 0; }
    mu[key] += dur;
    mn[key] += cnt;
  }
  /** 壳上 bind 不带 ui.js 画像时，用已解析 seg 自己汇总各 chunk 模块。 */
  function deriveProfile(st) {
    var D = datasetApi();
    var rec = st && st.rec;
    if (!D || !rec || !st.segs) return null;
    var model = rec.model;
    var modUs = {}, modN = {};
    var chunks = [];
    function scan(seg, passIdx, gBase, cMod, cN) {
      if (!seg || !seg.passes || !seg.passes[passIdx] || !seg.windows) return false;
      var ws = D.modelWindowsOfPass(seg, seg.passes[passIdx]);
      if (!ws.length) return false;
      var packed = D.unitsOfWindows(ws);
      var units = packed.units || [];
      var wl = [], gl = [], ol = [];
      units.forEach(function (u, j) {
        var gj = gBase + j;
        wl.push(u.w0); gl.push(gj); ol.push(0);
        if (u.w1) { wl.push(u.w1); gl.push(gj); ol.push(1); }
      });
      var per = busyOn(seg, wl);
      var any = false;
      for (var i = 0; i < wl.length; i++) {
        if (!(per[i] > 0)) continue;
        any = true;
        var key = windowKey(model, gl[i], wl[i], ol[i]);
        addBucket(modUs, modN, key, per[i], 1);
        if (cMod) addBucket(cMod, cN, key, per[i], 1);
      }
      return any;
    }
    if (rec.form !== 'run' || st.cardKey) {
      var rk = st.cardKey || (rec.ranks && rec.ranks[0] && rec.ranks[0].key);
      var seg = segGet(st.segs, rk);
      var mpis = modelPassIdx(seg);
      var gBase = 1;
      if (st.cardKey) {
        var stage = stageOfKey(rec, st.cardKey);
        if (stage && stage.layerRange && stage.layerRange[0] > 0) gBase = stage.layerRange[0];
      } else if (rec.ppPrefix && rec.ppPrefix.tail && rec.ppPrefix.total && rec.ppPrefix.layers) {
        gBase = rec.ppPrefix.total - rec.ppPrefix.layers + 1;
      }
      for (var ci = 0; ci < mpis.length; ci++) {
        var cMod = {}, cN = {};
        if (!scan(seg, mpis[ci], gBase, cMod, cN)) continue;
        var ph = (seg.passes[mpis[ci]] || {}).phase || null;
        chunks.push({ k: ci + 1, phase: ph, modUs: cMod, modN: cN });
      }
    } else {
      var stSets = [];
      (rec.stages || []).forEach(function (stage) {
        if (!stage.repKey || !stage.layerRange || stage.layerRange[0] <= 0) return;
        var sg = segGet(st.segs, stage.repKey);
        var mpis = modelPassIdx(sg);
        if (!sg || !mpis.length) return;
        stSets.push({ stage: stage, sg: sg, mpis: mpis });
      });
      var kMax = 0;
      stSets.forEach(function (sc) { if (sc.mpis.length > kMax) kMax = sc.mpis.length; });
      for (var ck = 1; ck <= kMax; ck++) {
        var cMod = {}, cN = {}, ph1 = null, any = false;
        stSets.forEach(function (sc) {
          if (ck > sc.mpis.length) return;
          if (scan(sc.sg, sc.mpis[ck - 1], sc.stage.layerRange[0], cMod, cN)) any = true;
          if (!ph1) ph1 = (sc.sg.passes[sc.mpis[ck - 1]] || {}).phase || null;
        });
        if (any) chunks.push({ k: ck, phase: ph1, modUs: cMod, modN: cN });
      }
    }
    if (!chunks.length && !Object.keys(modUs).length) return null;
    return { whole: rec.form !== 'run', modUs: modUs, modN: modN, chunks: chunks };
  }
  function profileOf(st) {
    var p = st && st.profile;
    if (p && (p.modUs || (p.chunks && p.chunks.length))) return p;
    return deriveProfile(st) || p || null;
  }
  function timingItemsFromSegs(st) {
    var rec = st && st.rec;
    if (!rec || !st.segs) return [];
    var items = [];
    if (rec.form !== 'run' || st.cardKey) {
      var rk = st.cardKey || (rec.ranks && rec.ranks[0] && rec.ranks[0].key);
      var seg = segGet(st.segs, rk);
      modelPassIdx(seg).forEach(function (pi, i) {
        var p = seg.passes[pi];
        items.push({ k: i + 1, phase: p.phase || null, us: p.d > 0 ? p.d : null });
      });
      return items;
    }
    var stage = null;
    (rec.stages || []).some(function (s) {
      if (s && s.repKey) { stage = s; return true; }
      return false;
    });
    if (!stage) return [];
    var seg = segGet(st.segs, stage.repKey);
    var idxs = modelPassIdx(seg);
    var phases = stage.passPhases || [];
    var n = Math.max(idxs.length, phases.length);
    for (var k = 0; k < n; k++) {
      var p = idxs[k] != null && seg ? seg.passes[idxs[k]] : null;
      items.push({
        k: k + 1,
        phase: (p && p.phase) || phases[k] || null,
        us: p && p.d > 0 ? p.d : null
      });
    }
    return items;
  }

  /** Prefill/Decode chunk 耗时（负载分析相位）。混部 Prefill 标签可能含 decode 算子。 */
  function get_phase_timings(args, stIn) {
    var st = openCard(stateOf(stIn), args);
    if (st && st.error && !st.rec) return st;
    var miss = needRec(st);
    if (miss) return miss;
    var rec = st.rec;
    var items = timingItemsFromSegs(st);
    if (!st.cardKey && !items.length && rec.passes && rec.passes.length) {
      rec.passes.forEach(function (p) {
        if (p.sampling) return;
        items.push({ k: p.k, phase: p.phase || null, us: p.d > 0 ? p.d : null });
      });
    } else if (!st.cardKey && st.profile && st.profile.chunks && st.profile.chunks.length) {
      st.profile.chunks.forEach(function (ck) {
        var tot = 0, has = false;
        Object.keys(ck.modUs || {}).forEach(function (k) {
          if (ck.modUs[k] > 0) { tot += ck.modUs[k]; has = true; }
        });
        items.push({ k: ck.k, phase: ck.phase || null, us: has ? tot : null });
      });
    } else if (!st.cardKey && rec.form === 'run' && rec.stages && rec.stages[0] && rec.stages[0].passPhases) {
      rec.stages[0].passPhases.forEach(function (ph, i) {
        items.push({ k: i + 1, phase: ph || null, us: null });
      });
    }
    var pre = [], dec = [], nUnlabeled = 0, nNoDur = 0;
    items.forEach(function (it) {
      if (it.phase !== 'prefill' && it.phase !== 'decode') { nUnlabeled++; return; }
      if (!(it.us > 0)) { nNoDur++; return; }
      if (it.phase === 'prefill') pre.push(it.us);
      else dec.push(it.us);
    });
    var nPrefill = 0, nDecode = 0;
    items.forEach(function (it) {
      if (it.phase === 'prefill') nPrefill++;
      else if (it.phase === 'decode') nDecode++;
    });
    return {
      nPrefill: nPrefill,
      nDecode: nDecode,
      nUnlabeled: nUnlabeled,
      nNoDuration: nNoDur,
      prefill: aggPhase(pre),
      decode: aggPhase(dec),
      mixedPrefillMayIncludeDecode: nPrefill > 0,
      note: nPrefill
        ? 'Prefill 相位在混部可能含同行 decode（负载分析 Prefill 优先），不要当成纯 prefill 步时。'
        : (nDecode ? '仅识别到 Decode 相位。' : '未识别 Prefill/Decode 相位。')
    };
  }

  function get_overview(args, stIn) {
    var st = stateOf(stIn);
    var miss = needRec(st);
    if (miss) return miss;
    var rec = st.rec;
    var s = rec.summary || {};
    var phases = get_phase_timings(args, st);
    return clip({
      name: rec.name || null,
      form: rec.form,
      confidence: rec.confidence,
      model: rec.model ? rec.model.id : null,
      layers: rec.layers || 0,
      stages: s.nStage || (rec.stages ? rec.stages.length : 0),
      chunks: s.chunkN || 0,
      phases: phases && !phases.error ? {
        nPrefill: phases.nPrefill,
        nDecode: phases.nDecode,
        prefillMean: phases.prefill && phases.prefill.mean,
        decodeMean: phases.decode && phases.decode.mean,
        mixedPrefillMayIncludeDecode: !!phases.mixedPrefillMayIncludeDecode
      } : null,
      ranges: rec.ranges || [],
      warnings: (rec.warnings || []).slice(0, 8),
      cards: cardsOf(st),
      defaultCard: (function () {
        var key = st.sel && st.sel.rk;
        var card = key ? cardOfKey(st, key) : null;
        return card ? { key: card.key, label: card.label } : (key ? { key: key } : null);
      })(),
      currentScope: st.label || '',
      selection: st.sel ? {
        kind: st.sel.kind, chunkK: st.sel.chunkK || null,
        layerJ: st.sel.layerJ || null, st: st.sel.st
      } : null
    });
  }

  function get_module_breakdown(args, stIn) {
    args = args || {};
    var st = openCard(stateOf(stIn), args);
    if (st && st.error && !st.rec) return st;
    var miss = needRec(st);
    if (miss) return miss;
    var p = profileOf(st);
    if (!p) return { error: '模块汇总尚未就绪（算子明细仍在解析或该数据集无分层结构）。' };
    var chunkK = args.chunkK != null ? +args.chunkK : null;
    if (chunkK && p.chunks) {
      var ck = null;
      for (var i = 0; i < p.chunks.length; i++) if (p.chunks[i].k === chunkK) ck = p.chunks[i];
      if (!ck) return { error: '没有 chunk ' + chunkK };
      var one = modList(ck.modUs, ck.modN);
      one.chunkK = chunkK;
      one.scope = 'chunk ' + chunkK;
      return clip(annotateCard(st, one));
    }
    var all = modList(p.modUs, p.modN);
    if (p.whole) {
      if (p.pre > 0) all.items.push({ key: 'pre', label: '前处理', us: p.pre, dur: us(p.pre), n: 0 });
      if (p.gap > 0) all.items.push({ key: 'gap', label: '窗间/未归属', us: p.gap, dur: us(p.gap), n: 0 });
      if (p.post > 0) all.items.push({ key: 'post', label: '后处理', us: p.post, dur: us(p.post), n: 0 });
      all.items.sort(function (a, b) { return b.us - a.us; });
      var tot = 0;
      all.items.forEach(function (m) { tot += m.us; });
      all.totalUs = tot;
      all.total = us(tot);
      all.items.forEach(function (m) { m.pct = tot > 0 ? +(m.us / tot * 100).toFixed(1) : 0; });
    }
    all.scope = chunkK ? ('chunk ' + chunkK) : (p.whole ? 'whole' : '全部 chunk 合计');
    if (!chunkK && p.chunks && p.chunks.length) {
      all.chunkCount = p.chunks.length;
    }
    return clip(annotateCard(st, all));
  }

  function resolveRange(st) {
    var rec = st.rec, sel = st.sel || { kind: 'file' };
    var segs = st.segs;
    if (!segs || !sel.rk) return { error: '当前没有可统计的卡数据。' };
    var get = typeof segs.get === 'function' ? function (k) { return segs.get(k); } : function (k) { return segs[k]; };
    var seg = get(sel.rk);
    if (!seg || !seg.rows) return { error: '这张卡的算子明细还没解析。', cardKey: sel.rk };
    var t0 = -Infinity, t1 = Infinity;
    if (sel.kind === 'pass' && sel.passIdx != null && seg.passes && seg.passes[sel.passIdx]) {
      t0 = seg.passes[sel.passIdx].s;
      t1 = seg.passes[sel.passIdx].e;
    } else if (sel.kind === 'layer' && sel.w0 != null && seg.windows) {
      var w0 = seg.windows[sel.w0];
      var w1 = sel.w1 != null ? seg.windows[sel.w1] : null;
      if (w0) { t0 = w0.s; t1 = w1 ? w1.e : w0.e; }
    } else if (sel.kind === 'pre' && rec.summary) {
      t0 = 0;
      t1 = rec.summary.modelStartUs != null ? rec.summary.modelStartUs : 0;
    } else if (sel.kind === 'post' && rec.summary) {
      t0 = rec.summary.modelEndUs != null ? rec.summary.modelEndUs : 0;
      t1 = Infinity;
    }
    return { seg: seg, t0: t0, t1: t1 };
  }

  function aggregateScope(st, nameFilt) {
    var ST = statsApi();
    if (!ST) return { error: '统计模块未加载。' };
    var rng = resolveRange(st);
    if (rng.error) return rng;
    var seg = rng.seg, map = seg.map, rows = seg.rows;
    var ft = nameFilt ? String(nameFilt).trim().toLowerCase() : '';
    var sub = [rows[0]];
    var minStart = seg.minStart || 0;
    for (var i = 1; i < rows.length; i++) {
      var row = rows[i];
      if (ft && map.has('name')) {
        var nm = String(map.get(row, 'name') || '').toLowerCase();
        var ok = nm.indexOf(ft) >= 0;
        if (!ok && map.has('shapes')) {
          ok = String(map.get(row, 'shapes') || '').toLowerCase().indexOf(ft) >= 0;
        }
        if (!ok) continue;
      }
      var sRel = null;
      if (map.has('start')) {
        var csv = csvApi();
        var num = csv && csv.num ? csv.num(map.get(row, 'start')) : +map.get(row, 'start');
        if (num === num) sRel = num - minStart;
      }
      if (sRel != null && (sRel < rng.t0 || sRel > rng.t1)) continue;
      sub.push(row);
    }
    var sem = st.sem || (g.PA && g.PA.models && g.PA.models.SEMANTICS) || null;
    if (!sem) {
      var models = nodeMod('models.js');
      if (models) sem = models.SEMANTICS;
    }
    return ST.aggregate({
      rows: sub, map: map, minStart: 0, scope: ST.scopeAll(), sem: sem
    });
  }

  function packOps(agg, topN) {
    var n = Math.min(Math.max(+topN || 20, 1), HOT_MAX);
    var ops = (agg.groups || []).slice(0, n).map(function (gr) {
      return {
        name: gr.name,
        shapes: gr.shapes || '',
        count: gr.count,
        durTotal: us(gr.durTotal),
        durUs: gr.durTotal,
        avg: us(gr.avg && gr.avg.v)
      };
    });
    return {
      nGroups: (agg.groups || []).length,
      nRows: agg.nRows,
      totalDur: us(agg.totals && agg.totals.durTotal),
      ops: ops
    };
  }

  function scopedState(st, args) {
    var scope = args && args.scope;
    if (scope === 'file' || scope === 'whole' || scope === 'all') {
      var rk = st.sel && st.sel.rk;
      return {
        rec: st.rec, segs: st.segs, sem: st.sem, profile: st.profile,
        sel: { rk: rk, kind: 'file' },
        label: '整份文件'
      };
    }
    return st;
  }

  function get_hot_ops(args, stIn) {
    args = args || {};
    var base = openCard(stateOf(stIn), args);
    if (base && base.error && !base.rec) return base;
    var st = scopedState(base, args);
    var miss = needRec(st);
    if (miss) return miss;
    var agg = aggregateScope(st, '');
    if (agg.error) return agg;
    var out = packOps(agg, args.topN);
    out.scope = st.label || (st.sel && st.sel.kind) || 'current';
    return clip(annotateCard(base, out));
  }

  function search_ops(args, stIn) {
    args = args || {};
    var base = openCard(stateOf(stIn), args);
    if (base && base.error && !base.rec) return base;
    var st = scopedState(base, args);
    var miss = needRec(st);
    if (miss) return miss;
    var q = String(args.q || args.name || '').trim();
    if (!q) return { error: '请提供 q（算子名或 shape 子串）。' };
    var agg = aggregateScope(st, q);
    if (agg.error) return agg;
    var out = packOps(agg, args.topN || 20);
    out.q = q;
    out.scope = st.label || 'current';
    return clip(annotateCard(base, out));
  }

  function commGroups(agg) {
    return (agg.groups || []).filter(function (gr) { return COMM_RE.test(gr.name || ''); });
  }

  function get_comm(args, stIn) {
    args = args || {};
    var base = openCard(stateOf(stIn), args);
    if (base && base.error && !base.rec) return base;
    var st = scopedState(base, { scope: 'file' });
    var miss = needRec(st);
    if (miss) return miss;
    var agg = aggregateScope(st, '');
    if (agg.error) return agg;
    var groups = commGroups(agg);
    var dur = 0, n = 0;
    groups.forEach(function (gr) { dur += gr.durTotal || 0; n += gr.count || 0; });
    var out = packOps({ groups: groups, nRows: n, totals: { durTotal: dur } }, args.topN || 20);
    out.scope = '通信';
    return clip(annotateCard(base, out));
  }

  function compare_cards(args, stIn) {
    args = args || {};
    var st = stateOf(stIn);
    var miss = needRec(st);
    if (miss) return miss;
    var specs = [];
    if (args.a) specs.push(args.a);
    if (args.b) specs.push(args.b);
    if (args.cards && args.cards.length) specs = args.cards.slice(0, 8);
    if (!specs.length) {
      cardsOf(st).forEach(function (c) {
        if (!c.err && specs.length < 8) specs.push(c.key);
      });
    }
    var items = [];
    specs.forEach(function (spec) {
      var one = stateForCard(st, spec);
      if (!one || one.error) {
        items.push({ card: String(spec), error: (one && one.error) || '无法解析卡', candidates: one && one.candidates });
        return;
      }
      var seg = segGet(one.segs, one.cardKey);
      if (!seg || !seg.rows) {
        items.push({ card: one.label, cardKey: one.cardKey, error: '这张卡的算子明细还没解析。' });
        return;
      }
      var agg = aggregateScope(one, '');
      if (agg.error) {
        items.push({ card: one.label, cardKey: one.cardKey, error: agg.error });
        return;
      }
      var groups = commGroups(agg);
      var commUs = 0, commN = 0;
      groups.forEach(function (gr) { commUs += gr.durTotal || 0; commN += gr.count || 0; });
      var hot = packOps(agg, args.topN || 5);
      var meta = cardOfKey(one, one.cardKey) || {};
      items.push({
        card: one.label,
        cardKey: one.cardKey,
        pp: meta.pp,
        tp: meta.tp,
        ep: meta.ep,
        representative: !!meta.representative,
        totalDur: hot.totalDur,
        totalUs: (agg.totals && agg.totals.durTotal) || 0,
        nRows: hot.nRows,
        commDur: us(commUs),
        commUs: commUs,
        commCount: commN,
        top: (hot.ops || []).slice(0, 5)
      });
    });
    return clip({ n: items.length, cards: items });
  }

  var INST_LIMIT = 30;
  var ALIGN_LIMIT = 30;
  var CARD_CHUNK_MAX = 32;
  var CHUNK_CLOSE_RATIO = 0.02;
  var CHUNK_OUT_MAX = 12;

  function cardSpecs(st, args, maxN) {
    var cap = maxN > 0 ? maxN : 8;
    var specs = [];
    if (args.cards && args.cards.length) specs = args.cards.slice(0, cap);
    else {
      if (args.a) specs.push(args.a);
      if (args.b) specs.push(args.b);
      if (args.card && !specs.length) specs.push(args.card);
    }
    if (!specs.length) {
      cardsOf(st).forEach(function (c) {
        if (!c.err && specs.length < cap) specs.push(c.key);
      });
    }
    var seen = {};
    var out = [];
    specs.forEach(function (s) {
      var k = String(s);
      if (seen[k]) return;
      seen[k] = true;
      out.push(s);
    });
    return out.slice(0, cap);
  }

  function unionBusyUs(iv) {
    if (!iv.length) return 0;
    iv.sort(function (a, b) { return a[0] - b[0]; });
    var lo = iv[0][0], hi = iv[0][1], tot = 0, i;
    for (i = 1; i < iv.length; i++) {
      if (iv[i][0] <= hi) {
        if (iv[i][1] > hi) hi = iv[i][1];
      } else {
        tot += hi - lo;
        lo = iv[i][0];
        hi = iv[i][1];
      }
    }
    tot += hi - lo;
    return tot;
  }

  function passCommInWindow(seg, pass) {
    var out = { commUs: 0, commN: 0, kernelUs: 0, computeUs: 0, busyUs: 0, idleUs: 0, nRows: 0 };
    var csv = csvApi();
    var map = seg && seg.map;
    var rows = seg && seg.rows;
    if (!pass || !csv || !map || !rows || !map.has || !map.has('name')) return out;
    var minStart = seg.minStart || 0;
    var i, row, name, start, dur, rel, lo, hi;
    var span = pass.d > 0 ? pass.d : (pass.e - pass.s);
    var iv = [];
    for (i = 1; i < rows.length; i++) {
      row = rows[i];
      if (!row) continue;
      start = csv.num(map.get(row, 'start'));
      dur = csv.num(map.get(row, 'dur'));
      if (start == null || dur == null || !(dur > 0)) continue;
      rel = start - minStart;
      if (rel >= pass.e || rel + dur <= pass.s) continue;
      lo = rel < pass.s ? pass.s : rel;
      hi = rel + dur > pass.e ? pass.e : rel + dur;
      if (!(hi > lo)) continue;
      out.nRows++;
      out.kernelUs += hi - lo;
      iv.push([lo, hi]);
      name = map.getTrim ? map.getTrim(row, 'name') : map.get(row, 'name');
      if (COMM_RE.test(name || '')) {
        out.commUs += hi - lo;
        out.commN++;
      }
    }
    out.computeUs = out.kernelUs - out.commUs;
    if (out.computeUs < 0) out.computeUs = 0;
    out.busyUs = unionBusyUs(iv);
    out.idleUs = span > out.busyUs ? span - out.busyUs : 0;
    return out;
  }

  /**
   * 按负载分析的模型 chunk（非采样 pass）跨卡比快慢。
   * 每段用 pass.d（层窗墙钟），同一 pp 内比；再累计各卡当慢次数与拖累 gapUs。
   */
  function compare_card_chunks(args, stIn) {
    args = args || {};
    var st = stateOf(stIn);
    var miss = needRec(st);
    if (miss) return miss;
    var specs = cardSpecs(st, args, CARD_CHUNK_MAX);
    if (!specs.length) return { error: '当前数据集没有卡列表。' };
    var phaseFilt = args.phase ? String(args.phase).toLowerCase() : '';
    if (phaseFilt && phaseFilt !== 'prefill' && phaseFilt !== 'decode') {
      return { error: 'phase 只能是 prefill 或 decode。' };
    }
    var closeRatio = args.closeRatio != null ? +args.closeRatio : CHUNK_CLOSE_RATIO;
    if (!(closeRatio >= 0) || closeRatio >= 1) closeRatio = CHUNK_CLOSE_RATIO;

    var opened = [];
    var noPass = 0;
    specs.forEach(function (spec) {
      var one = stateForCard(st, spec);
      if (!one || one.error) {
        opened.push({ card: String(spec), error: (one && one.error) || '无法解析卡', candidates: one && one.candidates });
        return;
      }
      var seg = segGet(one.segs, one.cardKey);
      if (!seg || !seg.rows) {
        opened.push({ card: one.label, cardKey: one.cardKey, error: '这张卡的算子明细还没解析。' });
        return;
      }
      var split = cardPasses(seg);
      if (!split.items.length) {
        noPass++;
        opened.push({
          card: one.label, cardKey: one.cardKey,
          error: '没有模型 chunk，也没有至少两步 ArgMax，无法按段比。'
        });
        return;
      }
      var meta = cardOfKey(one, one.cardKey) || {};
      var chunks = [];
      split.items.forEach(function (p, i) {
        if (!p) return;
        var ph = p.phase || null;
        if (phaseFilt && ph !== phaseFilt) return;
        var win = passCommInWindow(seg, p);
        var totalUs = p.d > 0 ? p.d : win.kernelUs;
        chunks.push({
          k: i + 1,
          phase: ph,
          nWin: p.nWin || 0,
          totalUs: totalUs,
          commUs: win.commUs,
          commN: win.commN,
          computeUs: win.computeUs,
          idleUs: win.idleUs,
          busyUs: win.busyUs,
          nRows: win.nRows
        });
      });
      opened.push({
        card: one.label,
        cardKey: one.cardKey,
        pp: meta.pp,
        tp: meta.tp,
        ep: meta.ep,
        metric: split.metric,
        nChunks: chunks.length,
        chunks: chunks
      });
    });

    var okCards = opened.filter(function (c) { return c.chunks && c.chunks.length; });
    if (okCards.length < 2) {
      return clip({
        error: '至少两张卡要有模型 chunk 或两步以上 ArgMax 才能按段比快慢卡。',
        cards: opened,
        nNoPass: noPass
      });
    }

    var byPp = {};
    okCards.forEach(function (c) {
      var pp = c.pp == null ? 0 : c.pp;
      if (!byPp[pp]) byPp[pp] = [];
      byPp[pp].push(c);
    });

    var acc = {};
    okCards.forEach(function (c) {
      acc[c.cardKey] = {
        card: c.card,
        cardKey: c.cardKey,
        pp: c.pp,
        tp: c.tp,
        ep: c.ep,
        slowN: 0,
        fastN: 0,
        slowPrefillN: 0,
        slowDecodeN: 0,
        dragUs: 0,
        hostGapN: 0,
        computeN: 0,
        waitN: 0,
        comparedN: 0
      };
    });

    var nCompared = 0, nImbalanced = 0, nBalanced = 0, nSkipped = 0, nTie = 0;
    var imbal = [];

    Object.keys(byPp).forEach(function (ppKey) {
      var group = byPp[ppKey];
      if (group.length < 2) {
        nSkipped++;
        return;
      }
      var kSet = {};
      group.forEach(function (c) {
        c.chunks.forEach(function (ck) { kSet[ck.k] = true; });
      });
      Object.keys(kSet).map(function (x) { return +x; }).sort(function (a, b) { return a - b; }).forEach(function (k) {
        var rows = [];
        group.forEach(function (c) {
          var hit = null;
          c.chunks.forEach(function (ck) { if (ck.k === k) hit = ck; });
          if (hit && hit.totalUs > 0) {
            rows.push({
              card: c.card,
              cardKey: c.cardKey,
              nWin: hit.nWin,
              totalUs: hit.totalUs,
              commUs: hit.commUs,
              computeUs: hit.computeUs || 0,
              idleUs: hit.idleUs || 0,
              phase: hit.phase
            });
          }
        });
        if (rows.length < 2) { nSkipped++; return; }
        var nWinMin = rows[0].nWin, nWinMax = rows[0].nWin;
        rows.forEach(function (r) {
          if (r.nWin < nWinMin) nWinMin = r.nWin;
          if (r.nWin > nWinMax) nWinMax = r.nWin;
        });
        if (nWinMin > 0 && nWinMax > nWinMin * 2) { nSkipped++; return; }

        nCompared++;
        rows.forEach(function (r) { acc[r.cardKey].comparedN++; });
        var maxUs = rows[0].totalUs, minUs = rows[0].totalUs;
        rows.forEach(function (r) {
          if (r.totalUs > maxUs) maxUs = r.totalUs;
          if (r.totalUs < minUs) minUs = r.totalUs;
        });
        var gapUs = maxUs - minUs;
        var close = !(maxUs > 0) || gapUs / maxUs < closeRatio;
        var ph = null;
        rows.forEach(function (r) { if (r.phase && !ph) ph = r.phase; });

        if (close) {
          nBalanced++;
          return;
        }
        nImbalanced++;
        var slow = rows.filter(function (r) { return r.totalUs === maxUs; });
        var fast = rows.filter(function (r) { return r.totalUs === minUs; });
        var uniqueSlow = slow.length === 1;
        var uniqueFast = fast.length === 1;
        if (!uniqueSlow) nTie++;
        if (uniqueSlow) {
          var sAcc = acc[slow[0].cardKey];
          sAcc.slowN++;
          sAcc.dragUs += gapUs;
          if (ph === 'prefill') sAcc.slowPrefillN++;
          else if (ph === 'decode') sAcc.slowDecodeN++;
        }
        if (uniqueFast) acc[fast[0].cardKey].fastN++;

        var kind = 'mixed';
        var dIdle = 0, dCompute = 0, dWait = 0, dComm = 0;
        if (uniqueSlow && uniqueFast) {
          dIdle = (slow[0].idleUs || 0) - (fast[0].idleUs || 0);
          dCompute = (slow[0].computeUs || 0) - (fast[0].computeUs || 0);
          dWait = (fast[0].commUs || 0) - (slow[0].commUs || 0);
          dComm = (slow[0].commUs || 0) - (fast[0].commUs || 0);
          if (dIdle > 0 && dIdle >= dCompute) kind = 'hostGap';
          else if (dCompute > 0 && dCompute > dIdle) kind = 'compute';
          else if (dWait > 0) kind = 'wait';
          else if (dComm > 0) kind = 'comm';
          if (kind === 'hostGap') acc[slow[0].cardKey].hostGapN++;
          else if (kind === 'compute') acc[slow[0].cardKey].computeN++;
          else if (kind === 'wait') acc[slow[0].cardKey].waitN++;
        }

        var rec = {
          k: k,
          phase: ph,
          slow: uniqueSlow ? slow[0].card : slow.map(function (r) { return r.card; }).join(','),
          fast: uniqueFast ? fast[0].card : fast.map(function (r) { return r.card; }).join(','),
          gapUs: Math.round(gapUs),
          gapDur: us(gapUs),
          kind: kind,
          dIdleUs: Math.round(dIdle),
          dComputeUs: Math.round(dCompute),
          dWaitUs: Math.round(dWait)
        };
        imbal.push(rec);
      });
    });

    var ranks = Object.keys(acc).map(function (k) { return acc[k]; });
    ranks.forEach(function (r) {
      r.dragDur = us(r.dragUs);
      r.appeared = r.slowN > 0;
    });
    ranks.sort(function (a, b) {
      if (b.dragUs !== a.dragUs) return b.dragUs - a.dragUs;
      if (b.slowN !== a.slowN) return b.slowN - a.slowN;
      return String(a.card).localeCompare(String(b.card));
    });
    var appeared = ranks.filter(function (r) { return r.appeared; }).map(function (r) { return r.card; });
    var worstDrag = ranks.length && ranks[0].dragUs > 0 ? ranks[0] : null;
    var rotating = appeared.length >= 2 && ranks[0] && ranks[1]
      && ranks[0].slowN > 0 && ranks[1].slowN > 0
      && ranks[0].slowN < nImbalanced;

    imbal.sort(function (a, b) { return b.gapUs - a.gapUs; });
    var worst = imbal.slice(0, 8);
    var chunksOut = imbal.slice(0, CHUNK_OUT_MAX);
    chunksOut.sort(function (a, b) {
      if (a.pp !== b.pp) return a.pp - b.pp;
      return a.k - b.k;
    });

    var nHostGap = 0, nComputeKind = 0, nWaitKind = 0, nCommKind = 0;
    imbal.forEach(function (r) {
      if (r.kind === 'hostGap') nHostGap++;
      else if (r.kind === 'compute') nComputeKind++;
      else if (r.kind === 'wait') nWaitKind++;
      else if (r.kind === 'comm') nCommKind++;
    });
    var cause = 'mixed';
    if (nHostGap >= nComputeKind && nHostGap >= nWaitKind && nHostGap >= nCommKind && nHostGap > 0) cause = 'hostGap';
    else if (nComputeKind >= nWaitKind && nComputeKind >= nCommKind && nComputeKind > 0) cause = 'compute';
    else if (nWaitKind >= nCommKind && nWaitKind > 0) cause = 'wait';
    else if (nCommKind > 0) cause = 'comm';

    var metric = (okCards[0] && okCards[0].metric) || 'passDur';
    var noteCore = metric === 'argmaxStep'
      ? '没有层窗/slot_mapping，按各卡第 i 次 ArgMax 切成一步。不是 msprof StepTraceTime。'
      : 'chunk 是负载分析的模型 pass（采样已排除），不是 msprof StepTraceTime。Prefill 标签在混部时可能含 decode。';
    return clip({
      metric: metric,
      closeRatio: closeRatio,
      nCards: okCards.length,
      nCompared: nCompared,
      nImbalanced: nImbalanced,
      nBalanced: nBalanced,
      nSkipped: nSkipped,
      nTie: nTie,
      nHostGap: nHostGap,
      nComputeKind: nComputeKind,
      nWaitKind: nWaitKind,
      nCommKind: nCommKind,
      cause: cause,
      rotating: !!rotating,
      appeared: appeared,
      worstDrag: worstDrag ? {
        card: worstDrag.card,
        cardKey: worstDrag.cardKey,
        slowN: worstDrag.slowN,
        dragUs: worstDrag.dragUs,
        dragDur: worstDrag.dragDur,
        hostGapN: worstDrag.hostGapN
      } : null,
      ranks: ranks,
      worst: worst,
      chunks: chunksOut,
      chunksOmitted: Math.max(0, imbal.length - chunksOut.length),
      errors: opened.filter(function (c) { return c.error; }),
      note: noteCore + ' kind=hostGap：慢卡设备核空隙更大（Host/PyTorch）。快卡 comm 更长是在等。不要用整段 launch 合计否定 HostBound。'
    });
  }

  function numField(map, row, key) {
    if (!map || !map.has || !map.has(key)) return null;
    var csv = csvApi();
    var raw = map.get(row, key);
    var n = csv && csv.num ? csv.num(raw) : +raw;
    return n === n ? n : null;
  }

  function openMany(st, args) {
    var miss = needRec(st);
    if (miss) return miss;
    var specs = cardSpecs(st, args);
    if (!specs.length) return { error: '当前数据集没有卡列表。' };
    var opened = [];
    specs.forEach(function (spec) {
      var one = stateForCard(st, spec);
      if (!one || one.error) {
        opened.push({ card: String(spec), error: (one && one.error) || '无法解析卡', candidates: one && one.candidates });
        return;
      }
      var seg = segGet(one.segs, one.cardKey);
      if (!seg || !seg.rows) {
        opened.push({ card: one.label, cardKey: one.cardKey, error: '这张卡的算子明细还没解析。' });
        return;
      }
      var meta = cardOfKey(one, one.cardKey) || {};
      opened.push({
        card: one.label,
        cardKey: one.cardKey,
        pp: meta.pp,
        tp: meta.tp,
        ep: meta.ep,
        minStart: seg.minStart || 0,
        seg: seg
      });
    });
    return { opened: opened };
  }

  function collectInstances(seg, q, t0, t1) {
    var map = seg.map;
    var rows = seg.rows || [];
    var items = [];
    if (!map || !map.has || !map.has('name')) return items;
    var hasShape = map.has('shapes');
    for (var i = 1; i < rows.length; i++) {
      var row = rows[i];
      if (!row) continue;
      var name = map.getTrim ? map.getTrim(row, 'name') : map.get(row, 'name');
      if (!name) continue;
      if (String(name).toLowerCase().indexOf(q) < 0) continue;
      var startUs = numField(map, row, 'start');
      if (startUs == null) continue;
      if (t0 != null && startUs < t0) continue;
      if (t1 != null && startUs > t1) continue;
      var durUs = numField(map, row, 'dur');
      var shape = '';
      if (hasShape) {
        shape = map.getTrim ? (map.getTrim(row, 'shapes') || '') : String(map.get(row, 'shapes') || '');
        if (shape.length > 200) shape = shape.slice(0, 200) + '…';
      }
      items.push({ name: String(name), shape: shape, startUs: startUs, durUs: durUs });
    }
    items.sort(function (a, b) { return a.startUs - b.startUs || a.durUs - b.durUs; });
    return items;
  }

  function boundNum(v) {
    if (v == null || v === '') return null;
    var n = +v;
    return n === n ? n : null;
  }

  function get_op_instances(args, stIn) {
    args = args || {};
    var q = String(args.q || args.name || '').trim().toLowerCase();
    if (!q) return { error: '请提供 q（算子名子串）。' };
    var many = openMany(stateOf(stIn), args);
    if (many.error) return many;
    var limit = Math.min(Math.max(+args.limit || INST_LIMIT, 1), INST_LIMIT);
    var t0 = boundNum(args.t0);
    var t1 = boundNum(args.t1);
    var cards = many.opened.map(function (one) {
      if (one.error) return { card: one.card, cardKey: one.cardKey, error: one.error, candidates: one.candidates };
      var all = collectInstances(one.seg, q, t0, t1);
      var shown = all.slice(0, limit);
      var row = {
        card: one.card,
        cardKey: one.cardKey,
        pp: one.pp,
        tp: one.tp,
        ep: one.ep,
        minStart: one.minStart,
        n: all.length,
        instances: shown.map(function (it, idx) {
          return { index: idx + 1, name: it.name, shape: it.shape, startUs: it.startUs, durUs: it.durUs };
        })
      };
      if (all.length > shown.length) {
        row.truncated = true;
        row.omitted = all.length - shown.length;
      }
      return row;
    });
    return { q: q, t0: t0, t1: t1, cards: cards };
  }

  function alignByPosition(lists, offset, limit, onlyIndex) {
    var maxN = 0;
    var minN = lists.length ? Infinity : 0;
    lists.forEach(function (list) {
      if (list.items.length > maxN) maxN = list.items.length;
      if (list.items.length < minN) minN = list.items.length;
    });
    if (!isFinite(minN)) minN = 0;
    var from = onlyIndex != null ? onlyIndex - 1 : Math.max(offset || 0, 0);
    var last = onlyIndex != null ? onlyIndex : maxN;
    var groups = [];
    var hidden = 0;
    for (var i = from; i < last; i++) {
      var cards = [];
      var missing = [];
      lists.forEach(function (list) {
        var it = list.items[i];
        var meta = list.meta;
        if (!it) {
          missing.push({ card: meta.card, cardKey: meta.cardKey });
          return;
        }
        cards.push({
          card: meta.card,
          cardKey: meta.cardKey,
          pp: meta.pp,
          tp: meta.tp,
          ep: meta.ep,
          shape: it.shape,
          startUs: it.startUs,
          durUs: it.durUs
        });
      });
      if (cards.length < 2 && onlyIndex == null) continue;
      if (onlyIndex == null && groups.length >= limit) { hidden++; continue; }
      groups.push({
        index: i + 1,
        n: cards.length,
        cards: cards,
        missing: missing.length ? missing : undefined
      });
    }
    var unmatched = [];
    var unmatchedN = 0;
    lists.forEach(function (list) {
      var n = Math.max(0, list.items.length - minN);
      unmatchedN += n;
      if (n) unmatched.push({ card: list.meta.card, cardKey: list.meta.cardKey, n: n });
    });
    var counts = lists.map(function (list) {
      return { card: list.meta.card, cardKey: list.meta.cardKey, n: list.items.length };
    });
    return {
      groups: groups,
      counts: counts,
      unmatchedN: unmatchedN,
      unmatched: unmatched,
      truncated: hidden > 0,
      omitted: hidden
    };
  }

  function align_op(args, stIn) {
    args = args || {};
    var q = String(args.q || args.name || '').trim().toLowerCase();
    if (!q) return { error: '请提供 q（算子名子串）。' };
    var many = openMany(stateOf(stIn), args);
    if (many.error) return many;
    var onlyIndex = boundNum(args.index);
    if (onlyIndex != null) onlyIndex = Math.round(onlyIndex);
    if (onlyIndex != null && onlyIndex < 1) return { error: 'index 从 1 开始，表示各卡上按执行顺序的第几次。' };
    var offset = Math.max(Math.round(boundNum(args.offset) || 0), 0);
    var byName = {};
    var nameOrder = [];
    var clocks = [];
    many.opened.forEach(function (one) {
      if (one.error) {
        clocks.push({ card: one.card, cardKey: one.cardKey, error: one.error });
        return;
      }
      clocks.push({ card: one.card, cardKey: one.cardKey, pp: one.pp, minStart: one.minStart });
      var items = collectInstances(one.seg, q, null, null);
      items.forEach(function (it) {
        var bucket = byName[it.name];
        if (!bucket) {
          bucket = { name: it.name, n: 0, lists: [] };
          byName[it.name] = bucket;
          nameOrder.push(it.name);
        }
        var list = null;
        for (var i = 0; i < bucket.lists.length; i++) {
          if (bucket.lists[i].meta.cardKey === one.cardKey) { list = bucket.lists[i]; break; }
        }
        if (!list) {
          list = { meta: one, items: [] };
          bucket.lists.push(list);
        }
        list.items.push(it);
        bucket.n++;
      });
    });
    nameOrder.sort(function (a, b) { return byName[b].n - byName[a].n; });
    var names = [];
    var left = ALIGN_LIMIT;
    var truncated = false;
    nameOrder.forEach(function (name) {
      var bucket = byName[name];
      var aligned = alignByPosition(bucket.lists, offset, left, onlyIndex);
      if (aligned.groups.length || aligned.unmatchedN) {
        names.push({
          name: name,
          nGroups: aligned.groups.length,
          counts: aligned.counts,
          groups: aligned.groups,
          unmatchedN: aligned.unmatchedN,
          unmatched: aligned.unmatched,
          truncated: aligned.truncated || undefined,
          omitted: aligned.omitted || undefined
        });
      }
      left -= aligned.groups.length;
      if (aligned.truncated) truncated = true;
    });
    return {
      q: q,
      by: 'index',
      index: onlyIndex,
      offset: onlyIndex == null ? offset : undefined,
      clocks: clocks,
      names: names,
      truncated: truncated || undefined
    };
  }

  function list_cards(args, stIn) {
    var st = stateOf(stIn);
    var miss = needRec(st);
    if (miss) return miss;
    var key = st.sel && st.sel.rk;
    var card = key ? cardOfKey(st, key) : null;
    return {
      defaultCard: card ? { key: card.key, label: card.label } : (key ? { key: key } : null),
      cards: cardsOf(st)
    };
  }

  function compare_chunks(args, stIn) {
    args = args || {};
    var st = openCard(stateOf(stIn), args);
    if (st && st.error && !st.rec) return st;
    var miss = needRec(st);
    if (miss) return miss;
    var p = profileOf(st);
    if (!p || !p.chunks || p.chunks.length < 2) {
      return { error: '当前数据集没有可比较的多个 chunk。' };
    }
    var a = +args.a || 1;
    var b = +args.b || 2;
    var ca = null, cb = null;
    p.chunks.forEach(function (ck) {
      if (ck.k === a) ca = ck;
      if (ck.k === b) cb = ck;
    });
    if (!ca || !cb) return { error: 'chunk 编号无效（有 ' + p.chunks.map(function (c) { return c.k; }).join(',') + '）。' };
    var la = modList(ca.modUs, ca.modN);
    var lb = modList(cb.modUs, cb.modN);
    var keys = {};
    la.items.forEach(function (m) { keys[m.key] = true; });
    lb.items.forEach(function (m) { keys[m.key] = true; });
    var delta = [];
    Object.keys(keys).forEach(function (k) {
      var ua = 0, ub = 0, na = 0, nb = 0, lab = k;
      la.items.forEach(function (m) { if (m.key === k) { ua = m.us; na = m.n; lab = m.label; } });
      lb.items.forEach(function (m) { if (m.key === k) { ub = m.us; nb = m.n; lab = m.label; } });
      delta.push({
        key: k, label: lab,
        aUs: ua, bUs: ub, diffUs: ub - ua,
        a: us(ua), b: us(ub), diff: us(Math.abs(ub - ua)),
        sign: ub === ua ? 0 : (ub > ua ? 1 : -1),
        nA: na, nB: nb
      });
    });
    delta.sort(function (x, y) { return Math.abs(y.diffUs) - Math.abs(x.diffUs); });
    return clip(annotateCard(st, {
      a: a, b: b,
      aTotal: la.total, bTotal: lb.total,
      delta: delta
    }));
  }

  function withState(st) {
    return {
      get_overview: function (a) { return get_overview(a, st); },
      get_phase_timings: function (a) { return get_phase_timings(a, st); },
      get_module_breakdown: function (a) { return get_module_breakdown(a, st); },
      get_hot_ops: function (a) { return get_hot_ops(a, st); },
      search_ops: function (a) { return search_ops(a, st); },
      compare_chunks: function (a) { return compare_chunks(a, st); },
      list_cards: function (a) { return list_cards(a, st); },
      get_comm: function (a) { return get_comm(a, st); },
      compare_cards: function (a) { return compare_cards(a, st); },
      compare_card_chunks: function (a) { return compare_card_chunks(a, st); },
      get_op_instances: function (a) { return get_op_instances(a, st); },
      align_op: function (a) { return align_op(a, st); }
    };
  }

  return {
    bind: bind,
    withState: withState,
    get_overview: get_overview,
    get_phase_timings: get_phase_timings,
    get_module_breakdown: get_module_breakdown,
    get_hot_ops: get_hot_ops,
    search_ops: search_ops,
    compare_chunks: compare_chunks,
    list_cards: list_cards,
    get_comm: get_comm,
    compare_cards: compare_cards,
    compare_card_chunks: compare_card_chunks,
    get_op_instances: get_op_instances,
    align_op: align_op,
    resolveCard: resolveCard,
    MAX_BYTES: MAX_BYTES,
    HOT_MAX: HOT_MAX
  };
});
