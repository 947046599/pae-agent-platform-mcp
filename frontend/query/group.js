/* group.js — 数据组 CRUD（瘦记录 + 按组隔离的调度 key）。
 * 同时只有一个 pa:group:active。不自动建默认组。浏览器 IndexedDB / Node 内存库。
 */
(function (root, factory) {
  if (root.PA && root.PA.group && typeof root.PA.group.create === 'function') {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PA.group;
    return;
  }
  var prev = root.PA && root.PA.group;
  var api = factory(root);
  if (prev && typeof prev === 'object') {
    ['bindUi', 'restore', 'applyActive', 'syncBusy', 'loadStore', 'renderBoard'].forEach(function (k) {
      if (typeof prev[k] === 'function' && typeof api[k] !== 'function') api[k] = prev[k];
    });
  }
  root.PA = root.PA || {};
  root.PA.group = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function (root) {
  'use strict';

  var LIST_KEY = 'pa:group:list';
  var ACTIVE_KEY = 'pa:group:active';
  var MIGRATE_KEY = 'pa:group:migrateAsked';
  var SLOTS = ['log', 'plot', 'stats'];
  var FAT_SLOTS = ['log', 'plot', 'stats', 'logP', 'logD', 'pdMode'];
  var MEMBER_KINDS = ['profiling', 'log', 'plot', 'stats', 'host'];
  var REMOVABLE_SOURCES = ['profiling', 'host', 'log', 'plot', 'stats', 'logP', 'logD'];

  var cache = { list: [], activeId: null, rec: null };
  var work = 0;
  var busyFns = [];
  var bridgeMode = null;
  var BRIDGE_BASE = '/local-api/groups';

  function store() {
    var s = root.PA && root.PA.store;
    if (!s || typeof s.kvGet !== 'function') throw new Error('store 未加载');
    return s;
  }

  function bridgeFetch() {
    if (typeof root.fetch === 'function') return root.fetch;
    if (typeof fetch === 'function') return fetch;
    return null;
  }

  function detectBridge() {
    if (bridgeMode !== null) return Promise.resolve(bridgeMode);
    var get = bridgeFetch();
    if (!get || typeof root.location === 'undefined') {
      bridgeMode = 'idb';
      return Promise.resolve(bridgeMode);
    }
    return get('/local-api/health', { cache: 'no-store' })
      .then(function (res) { return res.ok ? res.json() : null; })
      .then(function (info) {
        bridgeMode = info && info.groups_api ? 'bridge' : 'idb';
        return bridgeMode;
      })
      .catch(function () {
        bridgeMode = 'idb';
        return bridgeMode;
      });
  }

  function bridgeRequest(path, options) {
    var get = bridgeFetch();
    if (!get) return Promise.reject(new Error('当前环境不支持本地桥请求'));
    var init = Object.assign({ cache: 'no-store' }, options || {});
    init.headers = Object.assign({ 'content-type': 'application/json' }, init.headers || {});
    return get(BRIDGE_BASE + path, init).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || data.ok === false) throw new Error(data.message || '本地桥数据组请求失败');
        return data;
      });
    });
  }

  function normalizeRecord(rec) {
    if (!rec) return null;
    rec.members = normMembers(rec.members);
    return rec;
  }

  function bridgeRefresh() {
    return bridgeRequest('').then(function (data) {
      cache.list = data.items || [];
      cache.activeId = data.active || null;
      var records = data.records || [];
      cache.rec = normalizeRecord(records.find(function (rec) { return rec.id === cache.activeId; }) || null);
      return cache;
    });
  }

  function applyBridgeList(data) {
    cache.list = data.items || [];
    cache.activeId = data.active || null;
    var records = data.records || [];
    cache.rec = normalizeRecord(records.find(function (rec) { return rec.id === cache.activeId; }) || null);
    return cache.rec;
  }

  function bridgeFileUpload(groupId, slot, file) {
    var get = bridgeFetch();
    if (!get) return Promise.reject(new Error('当前环境不支持本地桥请求'));
    var query = new URLSearchParams({
      slot: String(slot || ''),
      name: String((file && file.name) || slot || 'file'),
      add: '0'
    });
    var url = BRIDGE_BASE + '/' + encodeURIComponent(groupId) + '/upload?' + query.toString();
    return get(url, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'content-type': (file && file.type) || 'application/octet-stream' },
      body: file
    }).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || data.ok === false) throw new Error(data.message || '本地桥文件上传失败');
        if (data.group && data.group.id === cache.activeId) cache.rec = normalizeRecord(data.group);
        return data;
      });
    });
  }

  function uploadSource(slot, file) {
    if (!slot || !file) return Promise.resolve(null);
    var groupId = cache.activeId;
    if (!groupId) return Promise.reject(new Error('请先选择数据组'));
    return detectBridge().then(function (mode) {
      if (mode !== 'bridge') return null;
      return bridgeFileUpload(groupId, slot, file);
    });
  }

  function listReferenceRoots() {
    var get = bridgeFetch();
    if (!get) return Promise.resolve([]);
    return get('/local-api/reference-roots', { cache: 'no-store' }).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || data.ok === false) throw new Error(data.message || '读取授权根目录失败');
        return data.roots || [];
      });
    });
  }

  function referenceSource(groupId, slot, rootId, relativePath, name) {
    if (!groupId || !slot || !rootId || !relativePath) {
      return Promise.reject(new Error('引用数据源缺少数据组、类型、授权根或相对路径'));
    }
    return detectBridge().then(function (mode) {
      if (mode !== 'bridge') return Promise.reject(new Error('当前未通过本地数据桥访问'));
      return bridgeRequest('/' + encodeURIComponent(groupId) + '/reference', {
        method: 'POST',
        body: JSON.stringify({
          slot: slot,
          root_id: rootId,
          path: relativePath,
          name: name || relativePath
        })
      }).then(function () {
        return bridgeRefresh().then(function () { return cache.rec; });
      });
    });
  }

  function selectReferenceDirectory(groupId, slot) {
    if (!groupId || !slot) return Promise.reject(new Error("请选择数据组及 Profiling 目录"));
    return detectBridge().then(function (mode) {
      if (mode !== "bridge") return Promise.reject(new Error("当前未通过本地数据桥访问"));
      return bridgeRequest("/" + encodeURIComponent(groupId) + "/select-reference", {
        method: "POST",
        body: JSON.stringify({ slot: slot })
      }).then(function (data) {
        if (data.cancelled) return { cancelled: true, rec: cache.rec };
        applyBridgeList(data);
        return {
          cancelled: false,
          root: data.selected_root || null,
          rec: cache.rec
        };
      });
    });
  }

  function removeSource(groupId, slot) {
    if (!groupId || REMOVABLE_SOURCES.indexOf(slot) < 0) return Promise.resolve(null);
    return detectBridge().then(function (mode) {
      if (mode !== 'bridge') return null;
      return bridgeRequest('/' + encodeURIComponent(groupId) + '/mount/' + encodeURIComponent(slot), {
        method: 'DELETE'
      }).then(applyBridgeList);
    });
  }

  function recKey(id) { return 'pa:group:' + id; }

  function schedKey(gid, slot) {
    return 'pa:g:' + gid + ':sched:' + slot;
  }

  function hostKey(gid) {
    return 'pa:g:' + gid + ':host:trace';
  }

  function emptyMembers() {
    return {
      profiling: null,
      scheduler: { log: null, plot: null, stats: null, logP: null, logD: null, pdMode: null },
      host: null,
      env: null,
      ibmc: null
    };
  }

  function normMembers(m) {
    var base = emptyMembers();
    if (!m || typeof m !== 'object') return base;
    if (m.profiling) base.profiling = m.profiling;
    var sch = m.scheduler || {};
    FAT_SLOTS.forEach(function (slot) {
      base.scheduler[slot] = sch[slot] || null;
    });
    base.host = m.host || null;
    base.env = m.env || null;
    base.ibmc = m.ibmc || null;
    return base;
  }

  function newId() {
    var rand = Math.floor(Math.random() * 1e9).toString(36);
    return 'g' + Date.now().toString(36) + rand;
  }

  function confirmFn(msg) {
    if (root.PA && typeof root.PA._groupConfirm === 'function') {
      return root.PA._groupConfirm(msg);
    }
    if (typeof window !== 'undefined' && typeof window.confirm === 'function') {
      return window.confirm(msg);
    }
    return false;
  }

  function promptFn(msg, def) {
    if (root.PA && typeof root.PA._groupPrompt === 'function') {
      return root.PA._groupPrompt(msg, def);
    }
    if (typeof window !== 'undefined' && typeof window.prompt === 'function') {
      return window.prompt(msg, def == null ? '' : def);
    }
    return def;
  }

  function onBusy(fn) { busyFns.push(fn); }

  function fireBusy() {
    var on = work > 0;
    for (var i = 0; i < busyFns.length; i++) {
      try { busyFns[i](on); } catch (e) { /* ignore */ }
    }
  }

  function beginWork() { work += 1; fireBusy(); }
  function endWork() { work = Math.max(0, work - 1); fireBusy(); }
  function isBusy() { return work > 0; }

  function listMeta() {
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        return bridgeRequest('').then(function (data) { return data.items || []; });
      }
      return store().kvGet(LIST_KEY).then(function (v) { return v || []; });
    });
  }

  function saveList(ls) {
    cache.list = ls || [];
    return store().kvSet(LIST_KEY, cache.list);
  }

  function get(id) {
    if (!id) return Promise.resolve(null);
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        return bridgeRequest('/' + encodeURIComponent(id))
          .then(function (data) { return normalizeRecord(data.group); })
          .catch(function () { return null; });
      }
      return store().kvGet(recKey(id)).then(function (rec) {
        if (!rec) return null;
        rec.members = normMembers(rec.members);
        return rec;
      });
    });
  }

  function put(rec) {
    rec.members = normMembers(rec.members);
    return store().kvSet(recKey(rec.id), rec).then(function () {
      if (cache.activeId === rec.id) cache.rec = rec;
      return rec;
    });
  }

  function refreshCache() {
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') return bridgeRefresh();
      return listMeta().then(function (ls) {
        cache.list = ls || [];
        return store().kvGet(ACTIVE_KEY);
      }).then(function (id) {
        cache.activeId = id || null;
        if (!cache.activeId) {
          cache.rec = null;
          return cache;
        }
        return get(cache.activeId).then(function (rec) {
          if (!rec) {
            cache.activeId = null;
            cache.rec = null;
            return store().kvDel(ACTIVE_KEY).then(function () { return cache; });
          }
          cache.rec = rec;
          return cache;
        });
      });
    });
  }

  function defaultName(ls) {
    var n = (ls || []).length + 1;
    var taken = {};
    (ls || []).forEach(function (m) { taken[m.name] = 1; });
    var name = '数据组 ' + n;
    while (taken[name]) {
      n += 1;
      name = '数据组 ' + n;
    }
    return name;
  }

  function create(name) {
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        var chosen = String(name || defaultName(cache.list || [])).trim() || defaultName(cache.list || []);
        return bridgeRequest('', {
          method: 'POST',
          body: JSON.stringify({ name: chosen, members: emptyMembers() })
        }).then(function (data) {
          var rec = normalizeRecord(data.group);
          return bridgeRefresh().then(function () {
            cache.activeId = rec.id;
            cache.rec = rec;
            return rec;
          });
        });
      }
      return listMeta().then(function (ls) {
        ls = ls || [];
        var rec = {
          id: newId(),
          name: String(name || defaultName(ls)).trim() || defaultName(ls),
          createdAt: Date.now(),
          members: emptyMembers()
        };
        ls.push({ id: rec.id, name: rec.name, createdAt: rec.createdAt });
        return put(rec).then(function () { return saveList(ls); }).then(function () {
          return setActive(rec.id).then(function () { return rec; });
        });
      });
    });
  }

  function rename(id, name) {
    name = String(name || '').trim();
    if (!id || !name) return Promise.resolve(null);
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        return bridgeRequest('/' + encodeURIComponent(id), {
          method: 'PATCH',
          body: JSON.stringify({ name: name })
        }).then(function (data) {
          var rec = normalizeRecord(data.group);
          return bridgeRefresh().then(function () { return rec; });
        });
      }
      return get(id).then(function (rec) {
        if (!rec) return null;
        rec.name = name;
        return put(rec).then(function () { return listMeta(); }).then(function (ls) {
          ls = (ls || []).map(function (m) {
            if (m.id === id) return { id: m.id, name: name, createdAt: m.createdAt };
            return m;
          });
          return saveList(ls).then(function () { return rec; });
        });
      });
    });
  }

  function dropSched(gid) {
    var s = store();
    return Promise.all(FAT_SLOTS.map(function (slot) { return s.kvDel(schedKey(gid, slot)); }));
  }

  function remove(id) {
    if (!id) return Promise.resolve(null);
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        return get(id).then(function (rec) {
          if (!rec) return null;
          return bridgeRequest('/' + encodeURIComponent(id), { method: 'DELETE' }).then(function () {
            return bridgeRefresh().then(function () { return rec; });
          });
        });
      }
      return get(id).then(function (rec) {
        if (!rec) return null;
        var ds = rec.members && rec.members.profiling;
        var pDel = (ds && store().deleteDataset)
          ? store().deleteDataset(ds).catch(function () { return null; })
          : Promise.resolve();
        return pDel.then(function () { return dropSched(id); }).then(function () {
          return store().kvDel(hostKey(id));
        }).then(function () {
          return store().kvDel(recKey(id));
        }).then(function () { return listMeta(); }).then(function (ls) {
          ls = (ls || []).filter(function (m) { return m.id !== id; });
          return saveList(ls).then(function () {
            if (cache.activeId !== id) return rec;
            var next = ls.length ? ls[ls.length - 1].id : null;
            return setActive(next).then(function () { return rec; });
          });
        });
      });
    });
  }

  function setActive(id) {
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        if (!id) return bridgeRefresh().then(function () { return null; });
        return bridgeRequest('/' + encodeURIComponent(id) + '/active', { method: 'POST' })
          .then(function () { return bridgeRefresh(); })
          .then(function () { return cache.rec; });
      }
      cache.activeId = id || null;
      if (!id) {
        cache.rec = null;
        return store().kvDel(ACTIVE_KEY).then(function () { return null; });
      }
      return store().kvSet(ACTIVE_KEY, id).then(function () { return get(id); }).then(function (rec) {
        cache.rec = rec;
        return rec;
      });
    });
  }

  function mergeScheduler(cur, patch) {
    var out = {
      log: cur.log, plot: cur.plot, stats: cur.stats,
      logP: cur.logP, logD: cur.logD, pdMode: cur.pdMode
    };
    FAT_SLOTS.forEach(function (slot) {
      if (Object.prototype.hasOwnProperty.call(patch, slot)) out[slot] = patch[slot] || null;
    });
    return out;
  }

  function patchMembers(id, patch) {
    if (!id || !patch) return Promise.resolve(null);
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') {
        return bridgeRequest('/' + encodeURIComponent(id) + '/members', {
          method: 'PATCH',
          body: JSON.stringify({ patch: patch })
        }).then(function (data) {
          var saved = normalizeRecord(data.group);
          if (cache.activeId === id) cache.rec = saved;
          return saved;
        });
      }
      return get(id).then(function (rec) {
        if (!rec) return null;
        var m = rec.members;
        if (Object.prototype.hasOwnProperty.call(patch, 'profiling')) {
          m.profiling = patch.profiling || null;
        }
        if (patch.scheduler) m.scheduler = mergeScheduler(m.scheduler, patch.scheduler);
        ['host', 'env', 'ibmc'].forEach(function (k) {
          if (Object.prototype.hasOwnProperty.call(patch, k)) m[k] = patch[k] || null;
        });
        rec.members = m;
        return put(rec);
      });
    });
  }

  function findProfilingOwner(datasetId) {
    if (!datasetId) return Promise.resolve(null);
    return listMeta().then(function (ls) {
      return (ls || []).reduce(function (p, meta) {
        return p.then(function (hit) {
          if (hit) return hit;
          return get(meta.id).then(function (rec) {
            if (rec && rec.members && rec.members.profiling === datasetId) return rec;
            return null;
          });
        });
      }, Promise.resolve(null));
    });
  }

  function snapshotMeta() {
    var rec = cache.rec;
    if (!rec) {
      return {
        group_id: null,
        group_name: null,
        ready: false,
        members: {},
        missing: MEMBER_KINDS.slice()
      };
    }
    var members = {};
    var missing = [];
    if (rec.members.profiling) members.profiling = rec.members.profiling;
    else missing.push('profiling');
    var sch = rec.members.scheduler || {};
    SLOTS.forEach(function (slot) {
      var name = sch[slot];
      if (name) members[slot] = name;
      else missing.push(slot);
    });
    ['logP', 'logD', 'pdMode'].forEach(function (slot) {
      var name = sch[slot];
      if (name) members[slot] = name;
    });
    if (rec.members.host) members.host = rec.members.host;
    else missing.push('host');
    var pdMode = sch.pdMode === 'disagg' ? 'disagg' : 'colocated';
    var hasProfiling = !!rec.members.profiling;
    var hasPlot = !!sch.plot;
    return {
      group_id: rec.id,
      group_name: rec.name,
      ready: true,
      members: members,
      missing: missing,
      precision: {
        tier: hasPlot && hasProfiling ? 'hybrid' : (hasPlot ? 'scheduler' : 'none'),
        pdMode: pdMode,
        hasProfiling: hasProfiling,
        hasPlot: hasPlot,
        deviceTable: false
      }
    };
  }

  function requireError() {
    if (!cache.activeId || !cache.rec) return { error: '请先新建并选择数据组' };
    return null;
  }

  function hasLegacy(vals) {
    var log = vals[0], plot = vals[1], stats = vals[2], last = vals[3], datasets = vals[4];
    if (log || plot || stats || last) return true;
    return !!(datasets && datasets.length);
  }

  function copyLegacySched(gid, slot, val) {
    if (!val) return Promise.resolve();
    return store().kvSet(schedKey(gid, slot), val);
  }

  function idbMaybeMigrate() {
    return store().kvGet(MIGRATE_KEY).then(function (asked) {
      if (asked) return null;
      return listMeta().then(function (ls) {
        if (ls && ls.length) {
          return store().kvSet(MIGRATE_KEY, 1).then(function () { return null; });
        }
        var s = store();
        return Promise.all([
          s.kvGet('pa:sched:log'),
          s.kvGet('pa:sched:plot'),
          s.kvGet('pa:sched:stats'),
          s.kvGet('pa:last'),
          s.list ? s.list() : Promise.resolve([])
        ]).then(function (vals) {
          if (!hasLegacy(vals)) {
            return store().kvSet(MIGRATE_KEY, 1).then(function () { return null; });
          }
          var ok = confirmFn('检测到此前工作台挂载的数据。是否收入新数据组「原工作台」？取消则保留文件但不再使用，请新建组后重新挂载。');
          return store().kvSet(MIGRATE_KEY, 1).then(function () {
            if (!ok) return null;
            return create('原工作台').then(function (rec) {
              var log = vals[0], plot = vals[1], stats = vals[2], last = vals[3];
              var sch = {
                log: log && log.name ? log.name : null,
                plot: plot && plot.name ? plot.name : null,
                stats: stats && stats.name ? stats.name : null
              };
              return Promise.all([
                copyLegacySched(rec.id, 'log', log),
                copyLegacySched(rec.id, 'plot', plot),
                copyLegacySched(rec.id, 'stats', stats)
              ]).then(function () {
                return patchMembers(rec.id, {
                  profiling: last || null,
                  scheduler: sch
                });
              });
            });
          });
        });
      });
    });
  }

  function maybeMigrate() {
    return detectBridge().then(function (mode) {
      if (mode === 'bridge') return null;
      return idbMaybeMigrate();
    });
  }

  function _resetForTest() {
    cache = { list: [], activeId: null, rec: null };
    work = 0;
    bridgeMode = null;
  }

  return {
    LIST_KEY: LIST_KEY,
    ACTIVE_KEY: ACTIVE_KEY,
    MIGRATE_KEY: MIGRATE_KEY,
    schedKey: schedKey,
    hostKey: hostKey,
    emptyMembers: emptyMembers,
    list: listMeta,
    get: get,
    create: create,
    rename: rename,
    remove: remove,
    setActive: setActive,
    patchMembers: patchMembers,
    uploadSource: uploadSource,
    removeSource: removeSource,
    listReferenceRoots: listReferenceRoots,
    referenceSource: referenceSource,
    selectReferenceDirectory: selectReferenceDirectory,
    bridgeMode: detectBridge,
    findProfilingOwner: findProfilingOwner,
    refreshCache: refreshCache,
    maybeMigrate: maybeMigrate,
    snapshotMeta: snapshotMeta,
    requireError: requireError,
    activeId: function () { return cache.activeId; },
    active: function () { return cache.rec; },
    activeName: function () { return cache.rec ? cache.rec.name : ''; },
    beginWork: beginWork,
    endWork: endWork,
    isBusy: isBusy,
    onBusy: onBusy,
    confirm: confirmFn,
    prompt: promptFn,
    _resetForTest: _resetForTest
  };
});
