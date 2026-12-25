/* importer.js — 导入编排：目录识别结果 → 逐文件解析 → DatasetRecord → blob 缓存
 * 双挂载（window.PA.importer / Node）。依赖注入以保持 Node 可测：
 *   deps = {
 *     parseText(text, dir)  同步 → {seg}|{err}（parse.worker.parseText 或主线程回退）
 *     readText(target)      async → { text } | { err }（浏览器经句柄/授权；测试可喂假数据）
 *     store                 PA.store API（可选：无则仅返回记录不落盘）
 *     worker?               Web Worker 接口（可选：无则全部主线程 parseText）
 *   }
 * 进度回调 onEvent({phase, cur, total, pct, msg})；phase: 'scan'|'parse'|'cache'|'done'|'err'
 *
 * 错误口径（需求原文）：
 *   - 目录形态不符 / 无 ASCEND_PROFILER_OUTPUT → ERR_MSG.notParsed（UI 提示层使用）
 *   - 有输出但无 kernel_detail* 命中（读取层模糊匹配，scanner.pickKernelName）→
 *     ERR_MSG.noKernelCsv（单 target 致命；run 中该 rank 记 err 容忍）
 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.importer = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var hasBlob = typeof Blob !== 'undefined';
  var hasGzip = hasBlob && typeof CompressionStream !== 'undefined'
    && typeof DecompressionStream !== 'undefined';
  var g = typeof globalThis !== 'undefined' ? globalThis
        : typeof window !== 'undefined' ? window
        : typeof self !== 'undefined' ? self : this;
  var dataset = (typeof module !== 'undefined' && module.exports)
    ? require('./dataset.js') : (g.PA && g.PA.dataset);
  if (!dataset) throw new Error('importer.js: 未找到 PA.dataset（请先加载 js/dataset.js）');

  /** gzip 文本 → {blob, gz}；环境不支持 gzip 时降级原文 */
  async function gzipText(text) {
    if (!hasGzip) return { blob: new Blob([text], { type: 'text/csv' }), gz: false };
    var ts = new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'));
    var b = await new Response(ts).blob();
    return { blob: b, gz: true };
  }
  async function gunzipText(blob, gz) {
    if (!gz) return blob.text();
    var ds = blob.stream().pipeThrough(new DecompressionStream('gzip'));
    return await new Response(ds).text();
  }

  /** rank 输入条目：rank 参数缺失（whole 无命名信息）时补零 */
  function rankEntry(t, extra) {
    var r = t.rank || {};
    var e = { key: t.key, dir: t.dir, dp: r.dp || 0, pp: r.pp || 0, tp: r.tp || 0,
              dcp: r.dcp || 0, ep: r.ep || 0, rn: r.rn || 0 };
    for (var k in extra) e[k] = extra[k];
    return e;
  }

  /**
   * run(cfg, deps)
   * cfg: { id, name, form:'run'|'whole', targets:[{key, dir, rank|null}], models, sem }
   *      targets 顺序即解析顺序；run 下每个 target 为 rank 目录（缺 csv 容忍记 err），
   *      whole 下仅 1 target（缺 csv → reject ERR_MSG.noKernelCsv）。
   * 返回 { rec }（DatasetRecord + rec.id/name/createdAt；blob 已按 storeApi 落盘）
   */
  async function run(cfg, deps) {
    var storeApi = deps.store || null;
    var evt = deps.onEvent || function () {};
    var ranks = [];
    var n = cfg.targets.length;
    for (var i = 0; i < n; i++) {
      var t = cfg.targets[i];
      evt({ phase: 'parse', key: t.key, cur: i, total: n, pct: i / n, msg: t.dir + ' 读取中' });
      var rd = await deps.readText(t); // {text}|{err}
      if (rd.err) {
        var fatal = rd.err;
        if (cfg.form === 'whole') {
          evt({ phase: 'err', key: t.key, cur: i, total: n, pct: i / n, msg: fatal });
          var e = new Error(fatal); e.code = 'noKernelCsv'; throw e;
        }
        evt({ phase: 'skip', key: t.key, cur: i + 1, total: n, pct: (i + 1) / n, msg: fatal });
        ranks.push(rankEntry(t, { err: fatal }));
        continue;
      }
      evt({ phase: 'parse', key: t.key, cur: i, total: n, pct: (i + 0.5) / n, msg: t.dir + ' 语义解析' });
      var pr = await deps.parseText(rd.text, t.dir);
      if (pr.err) {
        if (cfg.form === 'whole') { var e2 = new Error(pr.err); e2.code = 'parse'; throw e2; }
        evt({ phase: 'skip', key: t.key, cur: i + 1, total: n, pct: (i + 1) / n, msg: pr.err });
        ranks.push(rankEntry(t, { err: pr.err }));
        continue;
      }
      ranks.push(rankEntry(t, { seg: pr.seg }));
      if (deps.onSeg) { try { await deps.onSeg(t.key, pr.seg); } catch (e) {
        evt({ phase: 'warn', key: t.key, cur: i, total: n, pct: (i + 1) / n,
              msg: '结构快照缓存失败（' + ((e && e.message) || e) + '）' }); } }
      if (storeApi) {
        evt({ phase: 'cache', key: t.key, cur: i, total: n, pct: (i + 1) / n, msg: t.dir + ' 压缩缓存' });
        var g = await gzipText(rd.text);
        try { await storeApi.putBlob(cfg.id, t.key, g.blob, g.gz); }
        catch (qe) { evt({ phase: 'warn', key: t.key, cur: i, total: n, pct: (i + 1) / n,
                           msg: '缓存写入失败（' + (qe && qe.name || qe) + '），按轻量模式继续' }); }
      }
    }
    // 组装（dataset.assemble 需要 rank 输入数组含 seg|err 与并行参数）
    var assembled;
    if (cfg.form === 'run') {
      assembled = dataset.assemble({ form: 'run', ranks: ranks, models: cfg.models, sem: cfg.sem, name: cfg.name });
    } else {
      assembled = dataset.assemble({ form: 'whole', ranks: ranks, models: cfg.models, sem: cfg.sem });
    }
    assembled.id = cfg.id;
    assembled.name = cfg.name;
    assembled.createdAt = Date.now();
    evt({ phase: 'done', cur: n, total: n, pct: 1, msg: '完成' });
    return { rec: assembled };
  }

  /** 用已缓存 blob 重建 kernel 文本（视图统计用）；无缓存/解压失败 → null */
  async function readCached(storeApi, id, rankKey) {
    if (!storeApi) return null;
    var w = await storeApi.getBlob(id, rankKey);
    if (!w) return null;
    try { return await gunzipText(w.blob, w.gz); } catch (e) { return null; }
  }

  /**
   * remigrate(cfg, deps) —— 引擎语义升级（dataset.ENGINE_VER 变更）后，打开旧数据集时
   * 用导入时缓存的 CSV blob 重解析并重组装（无需重新授权目录/重新导入）。
   * cfg: { id, name, form, ranks:[{key,dir,dp,pp,tp,dcp,ep,rn,err?}], models, sem, createdAt? }
   *      ranks 即旧记录的 rec.ranks 元数据（并行坐标 + 失败原因）。
   * deps: { store, parseText(text,dir), onSeg?(key, slimSeg) }
   * 逐 rank：有缓存 → 当前引擎重解析（新 slim 经 onSeg 落盘，刷新精简快照）；
   * 无缓存/解析失败 → 保留原 err 条目（与导入时同口径容忍）。
   * 组装沿用 dataset.assemble（自动带上新 ENGINE_VER）；全部 rank 均无可用缓存 →
   * 返回 null（调用方沿用旧记录并提示重新导入）。
   */
  async function remigrate(cfg, deps) {
    var ranks = [], any = false;
    for (var i = 0; i < cfg.ranks.length; i++) {
      var rm = cfg.ranks[i];
      var e = { key: rm.key, dir: rm.dir, dp: rm.dp || 0, pp: rm.pp || 0, tp: rm.tp || 0,
                dcp: rm.dcp || 0, ep: rm.ep || 0, rn: rm.rn || 0 };
      var text = await readCached(deps.store, cfg.id, rm.key);
      if (text != null) {
        var pr = await deps.parseText(text, rm.dir);
        if (!pr.err) {
          any = true;
          ranks.push(Object.assign({}, e, { seg: pr.seg }));
          if (deps.onSeg) { try { await deps.onSeg(rm.key, pr.seg); } catch (se) {} }
          continue;
        }
      }
      ranks.push(Object.assign({}, e, { err: rm.err || '缓存缺失，无法重解析' }));
    }
    if (!any) return null;
    if (cfg.form !== 'run' && !(ranks[0] && ranks[0].seg)) return null; // whole 唯一 rank 无缓存 → 无法重建
    var rec = dataset.assemble({
      form: cfg.form, ranks: ranks, models: cfg.models, sem: cfg.sem, name: cfg.name
    });
    rec.id = cfg.id;
    rec.name = cfg.name;
    rec.createdAt = cfg.createdAt || Date.now();
    return { rec: rec };
  }

  return {
    gzipText: gzipText,
    gunzipText: gunzipText,
    run: run,
    readCached: readCached,
    remigrate: remigrate,
    supportsGzip: function () { return hasGzip; }
  };
});
