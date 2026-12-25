/* layer-repeat.js — 先按重复出现的算子把层切开，再拿单层对结构路径。
 *
 * 切层不看模型库：某个核名以稳定间隔反复出现，间隔内的算子集合又差不多，
 * 这一段就是一层。同一层的花样再整段重复，就是同一次 chunk 里的多次前向。
 * 对路径时，融合节点命中外层 profile 即完成这一步；没命中就按 inner 顺序对。
 * parallel 的分支谁先出现都可以。核的 profiling 名称包含这条 profile 才算命中，大小写不敏感。
 */
(function (root) {
  'use strict';

  var MIN_SCORE = 0.52;
  var MIN_LEAD = 0.06;
  var MAX_REPEATS = 4096;

  function loadPaths() {
    if (root.PA && root.PA.structurePath) return root.PA.structurePath;
    if (typeof require === 'function') {
      try { return require('./structure-path.js'); } catch (e) { return null; }
    }
    return null;
  }

  function extensionsOf(paths) {
    var all = [];
    function walk(step) {
      if (!step) return;
      (step.p || []).forEach(function (n) { if (all.indexOf(n) < 0) all.push(n); });
      (step.i || []).forEach(walk);
      (step.a || []).forEach(function (branch) { branch.forEach(walk); });
    }
    (paths || []).forEach(function (model) {
      (model.segments || []).forEach(function (seg) { (seg.steps || []).forEach(walk); });
    });
    var ext = Object.create(null);
    for (var i = 0; i < all.length; i++) {
      var list = [];
      for (var j = 0; j < all.length; j++) {
        if (all[j].length > all[i].length && all[j].indexOf(all[i]) >= 0) list.push(all[j]);
      }
      if (list.length) ext[all[i]] = list;
    }
    return ext;
  }

  function segmentAt(model, layerNo) {
    var segs = model.segments || [];
    for (var i = 0; i < segs.length; i++) {
      if (layerNo >= segs[i].from && layerNo <= segs[i].to) return segs[i];
    }
    return null;
  }

  function kernelHits(kernel, needles, ext) {
    var best = '';
    for (var i = 0; i < needles.length; i++) {
      var nd = needles[i];
      if (kernel.indexOf(nd) < 0) continue;
      var longer = ext[nd];
      var shadowed = false;
      if (longer) {
        for (var j = 0; j < longer.length; j++) {
          if (kernel.indexOf(longer[j]) >= 0) { shadowed = true; break; }
        }
      }
      if (!shadowed && nd.length > best.length) best = nd;
    }
    return best;
  }

  function findHit(step, names, cursor, ext) {
    var needles = step.p;
    if (!needles || !needles.length) return -1;
    for (var i = cursor; i < names.length; i++) {
      if (kernelHits(names[i], needles, ext)) return i;
    }
    return -1;
  }

  function matchSeq(steps, names, cursor, ext) {
    var hit = 0;
    var c = cursor;
    for (var i = 0; i < steps.length; i++) {
      var got = matchStep(steps[i], names, c, ext);
      if (got.ok) {
        hit++;
        c = got.cursor;
      }
    }
    return { hit: hit, total: steps.length, cursor: c, ratio: steps.length ? hit / steps.length : 0 };
  }

  function matchStep(step, names, cursor, ext) {
    if (!step) return { ok: false, cursor: cursor };
    if (step.a) {
      var any = false;
      var maxEnd = cursor;
      for (var b = 0; b < step.a.length; b++) {
        var got = matchSeq(step.a[b], names, cursor, ext);
        if (got.total && got.ratio + 1e-9 >= 0.5) {
          any = true;
          if (got.cursor > maxEnd) maxEnd = got.cursor;
        }
      }
      return { ok: any, cursor: any ? maxEnd : cursor };
    }
    if (step.p && step.p.length) {
      var fused = findHit(step, names, cursor, ext);
      if (fused >= 0) return { ok: true, cursor: fused + 1 };
    }
    if (step.i && step.i.length) {
      var inner = matchSeq(step.i, names, cursor, ext);
      if (inner.total && inner.ratio + 1e-9 >= 0.5) return { ok: true, cursor: inner.cursor };
    }
    return { ok: false, cursor: cursor };
  }

  function matchBlock(names, steps, ext) {
    var got = matchSeq(steps, names, 0, ext || {});
    return got.ratio;
  }

  function modeGap(pos) {
    if (pos.length < 4) return null;
    var gaps = [];
    for (var i = 1; i < pos.length; i++) gaps.push(pos[i] - pos[i - 1]);
    gaps.sort(function (a, b) { return a - b; });
    var best = null;
    var j = 0;
    for (var i = 0; i < gaps.length; i++) {
      while (gaps[i] > gaps[j] * 1.28) j++;
      var len = i - j + 1;
      if (!best || len > best.len) best = { len: len, gap: gaps[(i + j) >> 1] };
    }
    if (!best || best.len < gaps.length * 0.55 || best.gap < 6) return null;
    return { gap: best.gap, frac: best.len / gaps.length };
  }

  function splitRuns(pos, gap) {
    var runs = [];
    var cur = [pos[0]];
    for (var i = 1; i < pos.length; i++) {
      var d = pos[i] - pos[i - 1];
      if (d <= gap * 1.35 && d >= gap / 1.35) cur.push(pos[i]);
      else {
        if (cur.length) runs.push(cur);
        cur = [pos[i]];
      }
    }
    if (cur.length) runs.push(cur);
    return runs;
  }

  function boundaryOffsets(run, gap, names, model, ext) {
    var seg = segmentAt(model, 1);
    var first = seg && seg.steps && seg.steps[0];
    if (!first || !run.length) return [0];
    var origin = run[Math.min(8, run.length - 1)];
    var offs = [];
    for (var off = 0; off < gap; off++) {
      var start = origin - off;
      if (start < 0) continue;
      var block = names.slice(start, Math.min(names.length, start + gap));
      if (findHit(first, block, 0, ext) === 0) offs.push(off);
      if (offs.length >= 3) break;
    }
    return offs.length ? offs : [0];
  }

  function copyBlocks(run, gap, offset, names, startLayer, nLayers) {
    if (run[0] - offset < 0) return null;
    var blocks = [];
    for (var i = 0; i < nLayers; i++) {
      var tick = startLayer + i;
      if (tick >= run.length) return null;
      var start = run[tick] - offset;
      var end = (tick + 1 < run.length ? run[tick + 1] : run[tick] + gap) - offset;
      if (start < 0 || end > names.length || end <= start) return null;
      blocks.push(names.slice(start, end));
    }
    return blocks;
  }

  function scoreModel(run, gap, offset, names, model, ext, limit) {
    var layers = model.layers;
    var copies = [];
    if (run.length === layers) copies.push(0);
    else if (run.length % layers === 0) {
      var k = run.length / layers;
      copies.push(0);
      if (k > 1) copies.push(layers);
      if (k > 2) copies.push((k - 1) * layers);
    } else return null;
    var nLayers = limit && limit < layers ? limit : layers;
    var acc = 0;
    var n = 0;
    for (var c = 0; c < copies.length; c++) {
      var blocks = copyBlocks(run, gap, offset, names, copies[c], nLayers);
      if (!blocks) return null;
      for (var i = 0; i < nLayers; i++) {
        var seg = segmentAt(model, i + 1);
        if (!seg) return null;
        acc += matchBlock(blocks[i], seg.steps, ext);
        n++;
      }
    }
    return n ? acc / n : null;
  }

  /** 第一份前向的层界：与 copyBlocks 同一套起点，时间取排序后的核。 */
  function layerCuts(run, gap, offset, timed, layers) {
    if (!run || run[0] - offset < 0) return null;
    var cuts = [];
    for (var i = 0; i < layers; i++) {
      if (i >= run.length) return null;
      var start = run[i] - offset;
      var end = (i + 1 < run.length ? run[i + 1] : run[i] + gap) - offset;
      if (start < 0 || end > timed.length || end <= start) return null;
      var s = timed[start].s;
      var e = end < timed.length ? timed[end].s
        : (timed[end - 1].e != null ? timed[end - 1].e : timed[end - 1].s);
      if (!(e > s)) e = s + 1;
      cuts.push({ s: s, e: e });
    }
    return cuts;
  }

  function analyze(timed, paths) {
    paths = paths || loadPaths();
    if (!paths || !paths.length || !timed || timed.length < 300) return null;
    var extOf = Object.create(null);
    for (var ei = 0; ei < paths.length; ei++) extOf[paths[ei].id] = extensionsOf([paths[ei]]);
    var names = new Array(timed.length);
    var count = Object.create(null);
    for (var i = 0; i < timed.length; i++) {
      var key = String(timed[i].name || '').toLowerCase();
      names[i] = key;
      count[key] = (count[key] || 0) + 1;
    }
    var layerLens = [];
    for (var li = 0; li < paths.length; li++) {
      if (layerLens.indexOf(paths[li].layers) < 0) layerLens.push(paths[li].layers);
    }
    var cap = Math.min(25000, Math.floor(names.length / 3));
    var keys = [];
    for (var name in count) {
      var c = count[name];
      if (c < 40 || c > cap) continue;
      var per = names.length / c;
      if (per < 8 || per > 500) continue;
      var fits = false;
      for (var lj = 0; lj < layerLens.length; lj++) {
        if (c % layerLens[lj] === 0 && c / layerLens[lj] <= MAX_REPEATS) { fits = true; break; }
      }
      if (fits) keys.push(name);
    }
    var posOf = Object.create(null);
    keys.forEach(function (k) { posOf[k] = []; });
    for (var p = 0; p < names.length; p++) {
      var bucket = posOf[names[p]];
      if (bucket) bucket.push(p);
    }

    var ticks = [];
    for (var t = 0; t < keys.length; t++) {
      var pos = posOf[keys[t]];
      var mode = modeGap(pos);
      if (!mode) continue;
      var runs = splitRuns(pos, mode.gap);
      var usable = [];
      for (var r = 0; r < runs.length; r++) {
        if (runs[r].length >= 8) usable.push(runs[r]);
      }
      if (!usable.length) continue;
      var byLen = Object.create(null);
      for (var u = 0; u < usable.length; u++) {
        var len = usable[u].length;
        (byLen[len] = byLen[len] || []).push(usable[u]);
      }
      var interesting = false;
      for (var lenKey in byLen) {
        var len = +lenKey;
        for (var m = 0; m < paths.length; m++) {
          var layers = paths[m].layers;
          if (len === layers) interesting = true;
          else if (byLen[lenKey].length === 1 && len % layers === 0 && len / layers <= MAX_REPEATS) interesting = true;
        }
      }
      if (!interesting) continue;
      ticks.push({ name: keys[t], pos: pos, gap: mode.gap, frac: mode.frac, byLen: byLen });
    }
    ticks.sort(function (a, b) { return b.frac - a.frac || b.pos.length - a.pos.length; });
    if (ticks.length > 4) ticks = ticks.slice(0, 4);

    var best = null;
    for (var ti = 0; ti < ticks.length; ti++) {
      var tick = ticks[ti];
      for (var lenKey2 in tick.byLen) {
        var group = tick.byLen[lenKey2];
        var len2 = +lenKey2;
        for (var mi = 0; mi < paths.length; mi++) {
          var model = paths[mi];
          var repeats = 0;
          var run = null;
          if (len2 === model.layers) {
            run = group[0];
            repeats = group.length;
          } else if (group.length === 1 && len2 % model.layers === 0) {
            run = group[0];
            repeats = len2 / model.layers;
          }
          if (!run || repeats < 1 || repeats > MAX_REPEATS) continue;
          var ext = extOf[model.id];
          var offsets = boundaryOffsets(run, tick.gap, names, model, ext);
          for (var oi = 0; oi < offsets.length; oi++) {
            var offset = offsets[oi];
            var probe = scoreModel(run, tick.gap, offset, names, model, ext, 4);
            if (probe == null || probe < 0.28) continue;
            var score = scoreModel(run, tick.gap, offset, names, model, ext);
            if (score == null) continue;
            var cand = {
              modelId: model.modelId,
              structureId: model.id,
              chain: model.chain,
              layers: model.layers,
              repeats: repeats,
              score: score,
              tick: tick.name,
              offset: offset,
              _run: run,
              _gap: tick.gap
            };
            if (!best || score > best.score) best = cand;
          }
        }
      }
    }
    if (!best || best.score < MIN_SCORE) return null;
    var second = 0;
    for (var mi2 = 0; mi2 < paths.length; mi2++) {
      var model2 = paths[mi2];
      if (model2.modelId === best.modelId && model2.layers === best.layers) continue;
      if (model2.layers !== best.layers) continue;
      var tick2 = null;
      for (var ti2 = 0; ti2 < ticks.length; ti2++) if (ticks[ti2].name === best.tick) tick2 = ticks[ti2];
      if (!tick2) continue;
      var run2 = (tick2.byLen[model2.layers] || [])[0];
      if (!run2) continue;
      var ext2 = extOf[model2.id];
      var off2 = boundaryOffsets(run2, tick2.gap, names, model2, ext2)[0];
      var score2 = scoreModel(run2, tick2.gap, off2, names, model2, ext2);
      if (score2 != null && score2 > second) second = score2;
    }
    if (second && best.score - second < MIN_LEAD) return null;
    var cuts = layerCuts(best._run, best._gap, best.offset, timed, best.layers);
    if (!cuts) return null;
    return {
      modelId: best.modelId,
      structureId: best.structureId,
      chain: best.chain,
      layers: best.layers,
      repeats: best.repeats,
      score: Math.round(best.score * 1000) / 1000,
      lead: Math.round((best.score - second) * 1000) / 1000,
      cuts: cuts
    };
  }

  var api = { analyze: analyze, analyzePaths: analyze, matchBlock: matchBlock, MIN_SCORE: MIN_SCORE };
  root.PA = root.PA || {};
  root.PA.layerRepeat = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this);
