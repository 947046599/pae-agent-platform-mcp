/* host.js — 查询层宿主：当前数据组内挂载 Profiling 与调度三源、IndexedDB 恢复、register 到 PA.query。
 * Profiling 懒加载 scanner；调度懒加载 /vllm-scheduler/js/parser.js（不加载 ui.js / app.js）。
 */
(function (root) {
  'use strict';
  if (root.__paeQueryHost) return;
  root.__paeQueryHost = true;

  var ENGINE = [
    '/workload-analysis/js/util.js',
    '/workload-analysis/js/csv.js',
    '/workload-analysis/js/models.js',
    '/workload-analysis/js/seg.js',
    '/workload-analysis/js/stats.js',
    '/workload-analysis/js/dataset.js',
    '/workload-analysis/js/scanner.js',
    '/workload-analysis/js/store.js',
    '/workload-analysis/js/parse.worker.js',
    '/workload-analysis/js/importer.js',
    '/query/profiling.js',
    '/query/profiling_bridge.js',
    '/query/host_api.js',
    '/query/pipeline.js'
  ];
  var engineP = null;
  var groupHostP = null;
  var schedHostP = null;
  var currentMeta = null;
  var listeners = [];
  var busy = false;

  function on(evt, fn) { listeners.push([evt, fn]); }
  function fire(evt, data) {
    for (var i = 0; i < listeners.length; i++) {
      try { if (listeners[i][0] === evt) listeners[i][1](data); } catch (e) { /* ignore */ }
    }
  }

  function loadScript(src) {
    var url = (root.paeUrl ? root.paeUrl(src) : src);
    return new Promise(function (res, rej) {
      if (document.querySelector('script[data-pae-engine="' + src + '"]')) { res(); return; }
      var list = document.getElementsByTagName('script');
      for (var i = 0; i < list.length; i++) {
        var ssrc = list[i].src || '';
        if (ssrc.indexOf(src) !== -1) { res(); return; }
      }
      var s = document.createElement('script');
      s.src = url;
      s.async = false;
      s.setAttribute('data-pae-engine', src);
      s.onload = function () { res(); };
      s.onerror = function () { rej(new Error('加载失败 ' + src)); };
      document.head.appendChild(s);
    });
  }

  function loadEngine() {
    if (engineP) return engineP;
    engineP = ENGINE.reduce(function (p, src) {
      return p.then(function () { return loadScript(src); });
    }, Promise.resolve());
    return engineP;
  }

  function loadGroupHost() {
    if (groupHostP) return groupHostP;
    groupHostP = loadEngine().then(function () {
      return loadScript('/query/group.js');
    }).then(function () {
      return loadScript('/query/group_host.js');
    });
    return groupHostP;
  }

  function loadSchedHost() {
    if (schedHostP) return schedHostP;
    schedHostP = loadScript('/query/servicelog_map.js').then(function () {
      return loadScript('/query/scheduler_host.js');
    });
    return schedHostP;
  }

  var hostTraceP = null;
  function loadHostTraceHost() {
    if (hostTraceP) return hostTraceP;
    if (root.PA && root.PA.hostTrace) {
      hostTraceP = Promise.resolve();
      return hostTraceP;
    }
    hostTraceP = loadScript('/query/host_host.js');
    return hostTraceP;
  }

  function groupApi() { return root.PA && root.PA.group; }

  function activeGroupId() {
    var g = groupApi();
    return g && g.activeId ? g.activeId() : null;
  }

  function groupLabel() {
    var g = groupApi();
    return (g && g.activeName && g.activeName()) || '';
  }

  function setWork(on) {
    busy = !!on;
    var g = groupApi();
    if (!g) return;
    if (on) { if (g.beginWork) g.beginWork(); }
    else if (g.endWork) g.endWork();
  }

  function parallelOf(rec) {
    var SCAN = root.PA && root.PA.scanner;
    if (SCAN && SCAN.summarizeParallel) return SCAN.summarizeParallel(rec && rec.ranks);
    return { dp: null, tp: null, pp: null, ep: null };
  }

  function snapshot(rec, extra) {
    extra = extra || {};
    var par = parallelOf(rec);
    var g = groupApi();
    var meta = g && g.snapshotMeta ? g.snapshotMeta() : null;
    return {
      type: 'pae-query',
      action: extra.action || 'activated',
      source: 'profiling',
      id: rec && rec.id,
      name: rec && rec.name,
      ready: !!rec,
      model: rec && rec.model ? rec.model.id : null,
      layers: rec ? rec.layers : null,
      form: rec ? rec.form : null,
      dp: par.dp, tp: par.tp, pp: par.pp, ep: par.ep,
      label: groupLabel() || (rec && rec.name) || '',
      group_id: meta && meta.group_id || activeGroupId(),
      group_name: meta && meta.group_name || groupLabel(),
      issues: extra.issues || null
    };
  }

  function notify(meta) {
    currentMeta = meta;
    fire(meta.action || 'activated', meta);
    try { window.dispatchEvent(new CustomEvent('pae-query', { detail: meta })); } catch (e) {}
    var frame = document.getElementById('frame-workload');
    if (frame && frame.contentWindow) {
      try { frame.contentWindow.postMessage(meta, window.location.origin); } catch (e) {}
    }
    var agent = root.PA && root.PA.agent;
    if (agent && agent.setReady) agent.setReady(!!(meta && meta.ready));
    if (agent && agent.setScope) agent.setScope(groupLabel() || (meta && meta.label) || '');
  }

  function defaultRankKey(rec) {
    var stages = (rec && rec.stages) || [];
    for (var i = 0; i < stages.length; i++) {
      if (stages[i].repKey) return stages[i].repKey;
    }
    return rec && rec.ranks && rec.ranks[0] ? rec.ranks[0].key : null;
  }

  function bindProfiling(rec, segs) {
    var api = root.PA && root.PA.profiling;
    if (!api || !api.bind) return;
    var rk = defaultRankKey(rec);
    api.bind(function () {
      return {
        rec: rec,
        segs: segs,
        sel: rk ? { rk: rk, kind: 'file' } : { kind: 'file' },
        label: rec && rec.name || '',
        profile: null
      };
    });
    api.ensureRank = function (spec) {
      if (!rec) return Promise.resolve({ error: '尚未打开数据集，请先导入 Profiling。' });
      var card = api.resolveCard({ rec: rec, segs: segs }, spec);
      if (!card) return Promise.resolve({ error: '请指定卡。' });
      if (card.error) return Promise.resolve(card);
      var cur = segs && (segs.get ? segs.get(card.key) : segs[card.key]);
      if (cur && cur.rows && cur.rows.length > 1) {
        return Promise.resolve({ key: card.key, label: card.label, loaded: true });
      }
      var IMP = root.PA && root.PA.importer;
      var parse = root.PA && root.PA.parse;
      if (!IMP || !parse || !root.PA.store || !rec.id) {
        return Promise.resolve({ error: '这张卡的算子明细还没解析。', key: card.key, label: card.label });
      }
      return IMP.readCached(root.PA.store, rec.id, card.key).then(function (text) {
        if (!text) return { error: '这张卡没有缓存的算子明细。', key: card.key, label: card.label };
        var seg;
        try { seg = parse.parseFull(text, card.dir || card.key); }
        catch (e) { return { error: (e && e.message) || '解析失败', key: card.key, label: card.label }; }
        if (!seg || seg.err || !seg.rows) {
          return { error: (seg && seg.err) || '解析失败', key: card.key, label: card.label };
        }
        if (segs.set) segs.set(card.key, seg);
        else segs[card.key] = seg;
        return { key: card.key, label: card.label, loaded: true };
      });
    };
    bindHostApi(rec);
  }

  var hostApis = typeof Map === 'function' ? new Map() : {};

  function hostApiPut(key, bag) {
    if (hostApis.set) hostApis.set(key, bag);
    else hostApis[key] = bag;
  }
  function hostApiGet(key) {
    return hostApis.get ? hostApis.get(key) : hostApis[key];
  }

  function readApiFile(dirHandle) {
    function allow(handle) {
      if (!handle || !handle.queryPermission) return Promise.resolve(true);
      return handle.queryPermission({ mode: 'read' }).then(function (perm) {
        if (perm === 'granted') return true;
        if (!handle.requestPermission) return false;
        return handle.requestPermission({ mode: 'read' }).then(function (next) {
          return next === 'granted';
        });
      }).catch(function () { return true; });
    }
    return allow(dirHandle).then(function (ok) {
      if (!ok) return Promise.reject(new Error('无法读取目录（无权限）'));
      return dirHandle.getDirectoryHandle('ASCEND_PROFILER_OUTPUT');
    }).then(function (asc) {
      return asc.getFileHandle('api_statistic.csv');
    }).then(function (fh) {
      return fh.getFile();
    }).then(function (file) {
      return file.text();
    });
  }

  function bindHostApi(rec) {
    var api = root.PA && root.PA.hostApi;
    if (!api || !api.bind) return;
    hostApis = typeof Map === 'function' ? new Map() : {};
    var rk = defaultRankKey(rec);
    api.bind(function () {
      return {
        rec: rec,
        apis: hostApis,
        sel: rk ? { rk: rk } : {},
        label: rec && rec.name || ''
      };
    });
    api.ensure = function (spec) {
      if (!rec) return Promise.resolve({ error: '尚未打开数据集，请先导入 Profiling。' });
      var prof = root.PA.profiling;
      var card = prof && prof.resolveCard
        ? prof.resolveCard({ rec: rec }, spec)
        : null;
      if (!card) return Promise.resolve({ error: '请指定卡。' });
      if (card.error) return Promise.resolve(card);
      if (hostApiGet(card.key) && hostApiGet(card.key).rows) {
        return Promise.resolve({ key: card.key, label: card.label, loaded: true });
      }
      var store = root.PA.store;
      var cacheKey = 'pa:ha:' + rec.id + ':' + card.key;
      function remember(parsed) {
        hostApiPut(card.key, parsed);
        if (store && store.kvSet && parsed && parsed.rows) {
          return store.kvSet(cacheKey, { rows: parsed.rows }).catch(function () { return null; })
            .then(function () { return { key: card.key, label: card.label, loaded: true }; });
        }
        return Promise.resolve({ key: card.key, label: card.label, loaded: true });
      }
      var cached = store && store.kvGet ? store.kvGet(cacheKey) : Promise.resolve(null);
      return cached.then(function (hit) {
        if (hit && hit.rows) return remember(hit);
        if (!store || !store.getHandles) {
          return { error: '这次挂载没有 api_statistic.csv。请在工作台重新挂载同一 Profiling 目录后再查 Host 接口。', key: card.key, label: card.label };
        }
        return store.getHandles(rec.id).then(function (map) {
          var handle = map && map.byKey && map.byKey[card.key];
          if (!handle && map && map.root && card.dir) {
            return map.root.getDirectoryHandle(card.dir).then(function (dir) {
              return readApiFile(dir);
            });
          }
          if (!handle) {
            return { error: '这次挂载没有 api_statistic.csv。请在工作台重新挂载同一 Profiling 目录后再查 Host 接口。', key: card.key, label: card.label };
          }
          return readApiFile(handle);
        }).then(function (textOrErr) {
          if (textOrErr && textOrErr.error) return textOrErr;
          if (typeof textOrErr !== 'string') {
            return { error: '这张卡没有 api_statistic.csv。', key: card.key, label: card.label };
          }
          var parsed = api.parseText(textOrErr);
          if (parsed.error) return { error: parsed.error, key: card.key, label: card.label };
          return remember(parsed);
        });
      }).catch(function (e) {
        var missing = e && (e.name === 'NotFoundError');
        return {
          error: missing ? '这张卡没有 api_statistic.csv。' : ((e && e.message) || '读取 Host API 失败'),
          key: card.key,
          label: card.label
        };
      });
    };
  }

  function rankDirOf(rec, key) {
    var r = (rec.ranks || []).filter(function (x) { return x.key === key; })[0];
    return r ? r.dir : key;
  }

  function neededKeys(rec) {
    var out = [];
    if (rec.form === 'whole') {
      if (rec.ranks && rec.ranks[0]) out.push(rec.ranks[0].key);
    } else {
      (rec.stages || []).forEach(function (st) {
        if (st.repKey && out.indexOf(st.repKey) < 0) out.push(st.repKey);
      });
      if (!out.length && rec.ranks && rec.ranks[0]) out.push(rec.ranks[0].key);
    }
    return out;
  }

  function hydrateFull(id, rec, segs) {
    var IMP = root.PA.importer;
    var keys = neededKeys(rec);
    return keys.reduce(function (p, key) {
      return p.then(function () {
        var cur = segs.get ? segs.get(key) : segs[key];
        if (cur && cur.rows) return;
        return IMP.readCached(root.PA.store, id, key).then(function (text) {
          if (!text || !root.PA.parse) return;
          var seg = root.PA.parse.parseFull(text, rankDirOf(rec, key));
          if (seg && !seg.err) {
            if (segs.set) segs.set(key, seg); else segs[key] = seg;
          }
        }).catch(function () { return null; });
      });
    }, Promise.resolve());
  }

  function clearProfiling() {
    var bridge = root.PA && root.PA.profilingBridge;
    if (bridge && bridge.clear) bridge.clear();
    var api = root.PA && root.PA.profiling;
    if (api && api.bind) api.bind(null);
    if (api) api.ensureRank = null;
    var hostApi = root.PA && root.PA.hostApi;
    if (hostApi && hostApi.bind) hostApi.bind(null);
    if (hostApi) hostApi.ensure = null;
    currentMeta = null;
    notify({
      type: 'pae-query',
      action: 'cleared',
      source: 'profiling',
      ready: false,
      id: null,
      label: groupLabel(),
      group_id: activeGroupId()
    });
    renderList([]);
  }

  function localActivate(id) {
    if (!id) {
      clearProfiling();
      return Promise.resolve(null);
    }
    return loadEngine().then(function () {
      var STORE = root.PA.store;
      return STORE.getRecord(id).then(function (rec) {
        if (!rec) {
          clearProfiling();
          return null;
        }
        var segs = typeof Map === 'function' ? new Map() : {};
        return STORE.listSegKeys(id).then(function (keys) {
          return Promise.all((keys || []).map(function (k) {
            var rankKey = k.slice(('pa:sg:' + id + ':').length);
            return STORE.getSeg(id, rankKey).then(function (seg) {
              if (!seg) return;
              if (segs.set) segs.set(rankKey, seg); else segs[rankKey] = seg;
            });
          }));
        }).then(function () {
          return hydrateFull(id, rec, segs);
        }).then(function () {
          bindProfiling(rec, segs);
          notify(snapshot(rec));
          renderList();
          return rec;
        });
      });
    });
  }

  function bridgeActivate(id) {
    var gid = activeGroupId();
    if (!gid || !root.PA || !root.PA.profilingBridge) return Promise.resolve(null);
    var bridge = root.PA.profilingBridge;
    return bridge.state(gid).then(function (state) {
      if (bridge.activate) bridge.activate(state);
      currentMeta = {
        id: gid,
        name: (state.overview && state.overview.name) || id,
        bridge: true,
        sourceVersion: state.source_version,
        overview: state.overview || null,
        cards: state.cards || []
      };
      notify({
        type: 'pae-query',
        action: 'activated',
        source: 'profiling',
        ready: true,
        id: gid,
        bridge: true,
        label: groupLabel(),
        group_id: gid,
        source_version: state.source_version || null
      });
      return state;
    }).catch(function (error) {
      clearProfiling();
      setStatus('加载桥侧 Profiling 失败：' + ((error && error.message) || error), 'bad');
      return null;
    });
  }

  function activate(id) {
    if (!id) {
      clearProfiling();
      return Promise.resolve(null);
    }
    var g = groupApi();
    if (g && typeof g.bridgeMode === 'function') {
      return g.bridgeMode().then(function (mode) {
        return mode === 'bridge' ? bridgeActivate(id) : localActivate(id);
      });
    }
    return localActivate(id);
  }

  function applyGroup(rec) {
    var ds = rec && rec.members && rec.members.profiling;
    if (!ds) {
      clearProfiling();
      return Promise.resolve(null);
    }
    return activate(ds);
  }

  function bindToGroup(datasetId) {
    var g = groupApi();
    var gid = activeGroupId();
    if (!g || !gid) return Promise.resolve();
    return g.patchMembers(gid, { profiling: datasetId || null });
  }

  function mountProfilingReference(gid, g, oldId) {
    setWork(true);
    if (typeof clearLog === 'function') clearLog();
    showProg(true);
    setProg(0, '请在系统窗口中选择 Profiling 原始目录');
    return g.selectReferenceDirectory(gid, 'profiling').then(function (selected) {
      if (!selected || selected.cancelled) {
        setProg(0, '已取消');
        return null;
      }
      var selectedRoot = selected.root || { name: 'profiling' };
      var rec = selected.rec || null;
      if (oldId && oldId !== selectedRoot.name && root.PA.store && root.PA.store.deleteDataset) {
        root.PA.store.deleteDataset(oldId).catch(function () { return null; });
      }
      clearProfiling();
      notify({
        type: 'pae-query',
        action: 'activated',
        source: 'profiling',
        ready: true,
        id: gid,
        bridge: true,
        label: groupLabel(),
        group_id: gid
      });
      setStatus('已引用 Profiling 目录「' + selectedRoot.name + '」（不复制文件）', 'ok');
      setProg(1, '已登记 Profiling 引用');
      return rec;
    }).catch(function (error) {
      var msg = (error && error.message) || String(error || '引用 Profiling 失败');
      setStatus(msg, 'bad');
      appendLog('err', msg);
      return null;
    }).finally(function () {
      setWork(false);
    });
  }

  function mountProfiling() {
    if (busy) return Promise.resolve(null);
    var g = groupApi();
    var gid = activeGroupId();
    if (!gid) {
      setStatus('请先新建数据组', 'bad');
      return Promise.resolve(null);
    }
    var curRec = g && g.active && g.active();
    var oldId = curRec && curRec.members && curRec.members.profiling;
    if (oldId) {
      var ok = g && g.confirm
        ? g.confirm('本组已有 Profiling，覆盖将删除旧缓存。继续？')
        : window.confirm('本组已有 Profiling，覆盖将删除旧缓存。继续？');
      if (!ok) return Promise.resolve(null);
    }
    if (g && typeof g.bridgeMode === 'function') {
      return g.bridgeMode().then(function (mode) {
        if (mode === 'bridge') return mountProfilingReference(gid, g, oldId);
        return runLocalMount(gid, g, oldId);
      });
    }
    return runLocalMount(gid, g, oldId);
  }

  function runLocalMount(gid, g, oldId) {
    setWork(true);
    if (typeof clearLog === 'function') clearLog();
    setStatus('正在选择目录…', '');
    showProg(true);
    setProg(0, '选择 Profiling 目录');
    return loadEngine().then(function () {
      var SCAN = root.PA.scanner;
      if (!SCAN || typeof SCAN.pickAndScan !== 'function') {
        throw new Error('扫描器未加载，无法挂载 Profiling');
      }
      return SCAN.pickAndScan().then(function (r) {
        if (!r) return null;
        var cls = r.cls;
        if (!cls || !cls.form) {
          setStatus(SCAN.ERR_MSG.notParsed, 'bad');
          appendLog('err', SCAN.ERR_MSG.notParsed);
          return null;
        }
        var planned = root.PA.pipeline.targetsFromScan(r);
        setStatus('本地目录：' + planned.rootName, '');
        appendLog('dim', '本地目录：' + planned.rootName);
        setProg(0.02, '本地目录：' + planned.rootName);
        return root.PA.pipeline.run({
          scanRes: r,
          targets: planned.targets,
          form: planned.form,
          rootName: planned.rootName,
          onLog: function (cls2, text) { appendLog(cls2, text); },
          onProgress: function (pct, msg) { setProg(pct, msg); }
        }).then(function (out) {
          out = out || {};
          if (out.aborted || out.fatal || !out.rec) {
            setStatus(out.fatal || '挂载失败', 'bad');
            return null;
          }
          var dropOld = (oldId && oldId !== out.rec.id && root.PA.store.deleteDataset)
            ? root.PA.store.deleteDataset(oldId).catch(function () { return null; })
            : Promise.resolve();
          return dropOld.then(function () {
            return bindToGroup(out.rec.id);
          }).then(function () {
            return hydrateFull(out.rec.id, out.rec, out.segs || new Map());
          }).then(function () {
            bindProfiling(out.rec, out.segs || new Map());
            notify(snapshot(out.rec, { issues: out.issues && out.issues.length ? out.issues : null }));
            renderList();
            var extra = out.issues && out.issues.length ? '（部分失败 ' + out.issues.length + '）' : '';
            setStatus('已挂载本地目录「' + out.rec.name + '」' + extra, extra ? 'bad' : 'ok');
            setProg(1, '完成：' + out.rec.name);
            return out.rec;
          });
        });
      });
    }).catch(function (e) {
      var SCAN = root.PA && root.PA.scanner;
      var msg = (SCAN && SCAN.handleError && SCAN.handleError(e)) || (e && e.message) || String(e);
      if (msg) {
        setStatus(msg, 'bad');
        appendLog('err', msg);
      }
      return null;
    }).finally(function () { setWork(false); });
  }

  function remove(id, name, confirmed) {
    if (!id) return Promise.resolve();
    if (!confirmed && !window.confirm('从本组移除「' + (name || id) + '」？将解除挂载并清理本机缓存，原始 Profiling 目录不会被删除。')) {
      return Promise.resolve();
    }
    var g = groupApi();
    var localRemove = function () {
      return loadEngine().then(function () { return root.PA.store.deleteDataset(id); });
    };
    var removeStore = g && typeof g.bridgeMode === 'function' && typeof g.removeSource === 'function'
      ? g.bridgeMode().then(function (mode) {
        return mode === 'bridge' ? g.removeSource(activeGroupId(), 'profiling') : localRemove();
      })
      : localRemove();
    return removeStore.then(function () {
      return bindToGroup(null);
    }).then(function () {
      if (currentMeta && currentMeta.id === id) clearProfiling();
      else renderList();
      setStatus('已解除 Profiling 挂载', 'ok');
    }).catch(function (e) {
      setStatus('删除失败：' + ((e && e.message) || e), 'bad');
    });
  }

  function restore() {
    return loadGroupHost().then(function () {
      return loadSchedHost();
    }).then(function () {
      if (root.PA.group && root.PA.group.bindUi) root.PA.group.bindUi();
      if (root.PA.schedHost && root.PA.schedHost.bindUi) root.PA.schedHost.bindUi();
      if (root.PA.group && root.PA.group.restore) return root.PA.group.restore();
    }).catch(function () { return null; });
  }

  function $(id) { return document.getElementById(id); }
  var hideTimer = null;
  var TAG = { ok: '完成', err: '失败', warn: '注意', dim: '信息' };

  function panel() { return $('mountPanel'); }

  function showPanel() {
    var p = panel();
    if (!p) return;
    if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
    p.hidden = false;
  }

  function hidePanelSoon(ms) {
    var p = panel();
    if (!p) return;
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(function () {
      hideTimer = null;
      hidePanelNow();
    }, ms == null ? 2800 : ms);
  }

  function hidePanelNow() {
    var p = panel();
    if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
    if (p) p.hidden = true;
    clearLog();
    showProg(false);
    var el = $('mountStatus');
    if (el) el.textContent = '';
  }

  function setPanelKind(kind) {
    var p = panel();
    if (!p) return;
    p.classList.remove('is-run', 'is-ok', 'is-bad');
    if (kind === 'ok') p.classList.add('is-ok');
    else if (kind === 'bad') p.classList.add('is-bad');
    else p.classList.add('is-run');
  }

  function setStatus(text, kind) {
    /* 空文案：收起状态条（如取消选文件），避免留下蓝点 + ✕ 空框 */
    if (!text) {
      hidePanelNow();
      return;
    }
    showPanel();
    if (kind === 'ok') setPanelKind('ok');
    else if (kind === 'bad') setPanelKind('bad');
    else setPanelKind('run');
    var el = $('mountStatus');
    if (el) el.textContent = text;
    if (kind === 'ok') hidePanelSoon(3200);
    if (kind === 'bad') hidePanelSoon(8000);
  }
  function showProg(on) {
    var el = $('mountProg');
    if (el) el.hidden = !on;
  }
  function setProg(pct, msg) {
    showPanel();
    if (busy) setPanelKind('run');
    showProg(true);
    var bar = $('mountBar');
    if (bar) bar.style.width = Math.round(Math.max(0, Math.min(1, pct || 0)) * 100) + '%';
    var m = $('mountProgMsg');
    if (m) m.textContent = msg || '';
  }
  function appendLog(cls, text) {
    showPanel();
    var box = $('mountLog');
    if (!box) return;
    box.hidden = false;
    var line = document.createElement('div');
    line.className = 'home-import-line ' + (cls || 'dim');
    var tag = document.createElement('span');
    tag.className = 'tag';
    tag.textContent = TAG[cls] || TAG.dim;
    var txt = document.createElement('span');
    txt.className = 'txt';
    txt.textContent = text;
    line.appendChild(tag);
    line.appendChild(txt);
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }
  function clearLog() {
    var box = $('mountLog');
    if (box) { box.textContent = ''; box.hidden = true; }
  }

  function bindDismiss() {
    var btn = $('btnMountDismiss');
    if (!btn || btn.getAttribute('data-pae-bound')) return;
    btn.setAttribute('data-pae-bound', '1');
    btn.addEventListener('click', function () {
      var p = panel();
      if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
      if (p) p.hidden = true;
      clearLog();
      showProg(false);
    });
  }

  function renderList(lsIn) {
    var box = $('mountList');
    if (!box) return;
    var go = function (ls) {
      box.textContent = '';
      if (!ls || !ls.length) {
        var empty = document.createElement('p');
        empty.className = 'home-mount-empty';
        empty.textContent = '本组尚未挂载 Profiling。选含 ASCEND_PROFILER_OUTPUT 的整模型目录；多卡时选含多个 dp*_pp*_tp*_…_rank*_…_ascend_pt 子目录的那一层。';
        box.appendChild(empty);
        return;
      }
      ls.forEach(function (m) {
        var row = document.createElement('div');
        row.className = 'home-mount-row' + (currentMeta && currentMeta.id === m.id ? ' is-on' : '');
        var info = document.createElement('div');
        info.className = 'home-mount-meta';
        var title = document.createElement('b');
        title.textContent = m.name || m.id;
        var sub = document.createElement('span');
        sub.textContent = (m.form === 'run' ? 'PP run' : 'whole')
          + ' · ' + (m.modelId || ('未知 ' + (m.layers || 0) + ' 层'))
          + (m.confidence ? ' · ' + m.confidence : '');
        info.appendChild(title);
        info.appendChild(sub);
        var acts = document.createElement('div');
        acts.className = 'home-mount-acts';
        var bDel = document.createElement('button');
        bDel.type = 'button';
        bDel.textContent = '移除';
        bDel.onclick = function () { remove(m.id, m.name); };
        acts.appendChild(bDel);
        row.appendChild(info);
        row.appendChild(acts);
        box.appendChild(row);
      });
    };
    if (lsIn) { go(lsIn); return; }
    var gid = activeGroupId();
    var rec = groupApi() && groupApi().active && groupApi().active();
    var ds = rec && rec.members && rec.members.profiling;
    if (!gid || !ds || !root.PA || !root.PA.store) { go([]); return; }
    root.PA.store.getMeta(ds).then(function (m) {
      go(m ? [m] : []);
    }).catch(function () { go([]); });
  }

  function bindUi() {
    var btn = $('btnMountProfiling');
    if (!btn || btn.getAttribute('data-pae-bound')) return;
    btn.setAttribute('data-pae-bound', '1');
    btn.addEventListener('click', function () {
      clearLog();
      mountProfiling();
    });
    renderList([]);
    loadSchedHost().then(function () {
      if (root.PA.schedHost && root.PA.schedHost.bindUi) root.PA.schedHost.bindUi();
    });
    loadHostTraceHost().then(function () {
      if (root.PA.hostTrace && root.PA.hostTrace.bindUi) root.PA.hostTrace.bindUi();
    });
  }

  root.PA = root.PA || {};
  // 合并而非整体替换:Gradio 动态注入的脚本不保证顺序,shell.js 可能先执行
  root.PA.host = Object.assign(root.PA.host || {}, {
    loadEngine: loadEngine,
    mountProfiling: mountProfiling,
    activate: activate,
    applyGroup: applyGroup,
    clearProfiling: clearProfiling,
    remove: remove,
    restore: restore,
    current: function () { return currentMeta; },
    isBusy: function () { return busy || !!(groupApi() && groupApi().isBusy && groupApi().isBusy()); },
    on: on,
    bindUi: bindUi,
    setImportStatus: setStatus,
    notifyCurrent: function () { if (currentMeta) notify(currentMeta); },
    notifyScheduler: function () {
      if (root.PA.schedHost) root.PA.schedHost.notify();
    },
    currentScheduler: function () {
      return root.PA.schedHost ? root.PA.schedHost.current() : null;
    }
  });

  function bootUi() {
    bindDismiss();
    bindUi();
    setTimeout(function () { restore(); }, 0);
  }
  function waitUi() {
    if (document.getElementById('groupBar') || document.getElementById('btnMountProfiling')) {
      bootUi();
      return;
    }
    var ob = new MutationObserver(function () {
      if (document.getElementById('groupBar') || document.getElementById('btnMountProfiling')) {
        ob.disconnect();
        bootUi();
      }
    });
    ob.observe(document.documentElement, { childList: true, subtree: true });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', waitUi);
  else waitUi();
})(typeof globalThis !== 'undefined' ? globalThis : window);
