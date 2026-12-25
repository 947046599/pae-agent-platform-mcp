/* store.js — IndexedDB 持久化（浏览器；Node 下自动降级内存模式）
 * 双挂载（window.PA.store / Node PA.store，Node 内仅 API 形状占位）。
 *
 * 结构：库 pa-prof-agent / store 'kv' / key 前缀：
 *   pa:list                数据集元信息数组 [{id,name,form,createdAt,modelId,layers,confidence}]
 *   pa:ds:{id}             DatasetRecord（纯 JSON，含 assemble 输出 + 每 rank 元数据）
 *   pa:h:{id}              目录句柄表 {root, byKey:{rankKey:dirHandle}}（FSA 句柄可结构化克隆）
 *   pa:b:{id}:{rankKey}    kernel_details.csv 文本 gzip Blob（{gz:true} 标记存于 pa:ds 元数据）
 *
 * 约束：file:// 同源可用；KeyPath 'k'。配额写入前 estimate，超 60% 发 'quota' 事件；
 * 写失败捕获 QuotaExceededError → 回调 onFull 降级（UI 提示轻量模式）。 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.store = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var DB = 'pae-mcp-workload';
  var STORE = 'kv';
  var ev = { cbs: [] };
  function on(evt, fn) { ev.cbs.push([evt, fn]); }
  function fire(evt, data) {
    for (var i = 0; i < ev.cbs.length; i++) {
      try { if (ev.cbs[i][0] === evt) ev.cbs[i][1](data); } catch (e) { /* ignore */ }
    }
  }

  var HAS_IDB = false;
  try { HAS_IDB = typeof indexedDB !== 'undefined' && globalThis.origin !== 'null'; }
  catch (error) { if (error.name !== 'SecurityError') throw error; }
  var mem = Object.create(null);       // 降级内存存储
  // Node / 无 indexedDB 环境：一开始即内存模式（否则首次 kvGet 落入 tx 抛错）
  var memMode = !HAS_IDB;
  var _db = null, _open = null;

  function reqToPromise(req) {
    return new Promise(function (res, rej) {
      req.onsuccess = function () { res(req.result); };
      req.onerror = function () { rej(req.error || new Error('IDB 请求失败')); };
    });
  }
  function open() {
    if (_db) return Promise.resolve(_db);
    if (_open) return _open;
    if (!HAS_IDB) {
      memMode = true;
      fire('warn', '当前环境无 IndexedDB，数据仅本次会话内存保留');
      return Promise.resolve(null);
    }
    _open = new Promise(function (res, rej) {
      var rq = indexedDB.open(DB, 1);
      rq.onupgradeneeded = function () {
        var db = rq.result;
        if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE, { keyPath: 'k' });
      };
      rq.onsuccess = function () { _db = rq.result; res(_db); };
      rq.onerror = function () { rej(rq.error); };
    });
    return _open;
  }
  function tx(mode, fn) {
    return open().then(function (db) {
      if (!db) throw new Error('store: IndexedDB 不可用');
      return new Promise(function (res, rej) {
        var t = db.transaction(STORE, mode);
        var s = t.objectStore(STORE);
        var out = fn(s);
        t.oncomplete = function () { res(out); };
        t.onerror = function () { rej(t.error || new Error('事务失败')); };
        t.onabort = function () { rej(t.error || new Error('事务中止')); };
      });
    });
  }

  /* ---------------- 基础 kv ---------------- */
  function kvGet(k) {
    if (memMode) return Promise.resolve(mem[k] !== undefined ? mem[k] : undefined);
    return tx('readonly', function (s) { return reqToPromise(s.get(k)); }).then(function (r) {
      return r ? r.v : undefined;
    });
  }
  function kvSet(k, v) {
    if (memMode) { mem[k] = v; return Promise.resolve(); }
    return tx('readwrite', function (s) { return reqToPromise(s.put({ k: k, v: v })); });
  }
  function kvDel(k) {
    if (memMode) { delete mem[k]; return Promise.resolve(); }
    return tx('readwrite', function (s) { return reqToPromise(s.delete(k)); });
  }
  /** 前缀遍历 → [key,...]（blob 级联删除用） */
  function kvKeys(prefix) {
    if (memMode) {
      return Promise.resolve(Object.keys(mem).filter(function (k) { return k.indexOf(prefix) === 0; }));
    }
    return open().then(function (db) {
      if (!db) return [];
      return new Promise(function (res, rej) {
        var t = db.transaction(STORE, 'readonly');
        var s = t.objectStore(STORE);
        var out = [], rq = s.openCursor(IDBKeyRange.bound(prefix, prefix + '￿'));
        rq.onsuccess = function () {
          var c = rq.result;
          if (c) { out.push(c.key); c.continue(); }
          else res(out);
        };
        rq.onerror = function () { rej(rq.error); };
      });
    });
  }

  /* ---------------- 数据集级 API ---------------- */
  function list() {
    return kvGet('pa:list').then(function (v) { return v || []; });
  }
  function getMeta(id) {
    return list().then(function (ls) {
      for (var i = 0; i < ls.length; i++) if (ls[i].id === id) return ls[i];
      return null;
    });
  }
  function putRecord(rec) { // rec = DatasetRecord（含 meta 字段）
    return kvSet('pa:ds:' + rec.id, rec)
      .then(function () { return kvGet('pa:list'); })
      .then(function (ls) {
        ls = ls || [];
        ls = ls.filter(function (m) { return m.id !== rec.id; });
        ls.push({ id: rec.id, name: rec.name || rec.id, form: rec.form,
                  createdAt: rec.createdAt || Date.now(),
                  modelId: rec.model ? rec.model.id : null,
                  layers: rec.layers, confidence: rec.confidence });
        return kvSet('pa:list', ls);
      });
  }
  function getRecord(id) { return kvGet('pa:ds:' + id); }
  function putHandles(id, handleMap) { return kvSet('pa:h:' + id, handleMap); }
  function getHandles(id) { return kvGet('pa:h:' + id); }

  function putBlob(id, rankKey, blob, gz) {
    var wrap = gz ? { gz: true, b: blob } : { gz: false, b: blob };
    return kvSet('pa:b:' + id + ':' + rankKey, wrap);
  }
  function getBlob(id, rankKey) {
    return kvGet('pa:b:' + id + ':' + rankKey).then(function (w) {
      if (!w) return null;
      return { blob: w.b, gz: !!w.gz };
    });
  }

  /* 精简 seg（结构树即时渲染；pa:sg:{id}:{rankKey} JSON） */
  function putSeg(id, rankKey, seg) { return kvSet('pa:sg:' + id + ':' + rankKey, seg); }
  function getSeg(id, rankKey) { return kvGet('pa:sg:' + id + ':' + rankKey); }
  function listSegKeys(id) { return kvKeys('pa:sg:' + id + ':'); }

  /** 级联删除：list 项 + ds 记录 + 句柄 + seg + 全部 rank blob */
  function deleteDataset(id) {
    return kvDel('pa:ds:' + id).then(function () { return kvDel('pa:h:' + id); })
      .then(function () { return kvKeys('pa:b:' + id + ':'); })
      .then(function (keys) {
        return Promise.all(keys.map(function (k) { return kvDel(k); }));
      })
      .then(function () { return kvKeys('pa:ha:' + id + ':'); })
      .then(function (keys) {
        return Promise.all(keys.map(function (k) { return kvDel(k); }));
      })
      .then(function () { return kvKeys('pa:sg:' + id + ':'); })
      .then(function (keys) {
        return Promise.all(keys.map(function (k) { return kvDel(k); }));
      })
      .then(function () { return kvGet('pa:list'); })
      .then(function (ls) {
        ls = (ls || []).filter(function (m) { return m.id !== id; });
        return kvSet('pa:list', ls);
      });
  }

  /* ---------------- 配额与降级 ---------------- */
  function estimate() {
    if (memMode) return Promise.resolve(null);
    return new Promise(function (res) {
      if (typeof navigator === 'undefined' || !navigator.storage || !navigator.storage.estimate) {
        return res(null);
      }
      navigator.storage.estimate().then(function (e) {
        res({ usage: e.usage || 0, quota: e.quota || 0,
              pct: (e.quota && e.usage) ? e.usage / e.quota : 0 });
      }, function () { res(null); });
    });
  }
  /** 写入前配额预报：>0.6 发 'quota' 事件（UI 顶部提示），>0.9 拒绝（返回 false） */
  function checkQuota(extraBytes) {
    return estimate().then(function (e) {
      if (!e) return true;
      var fut = e.usage + (extraBytes || 0);
      var p = fut / e.quota;
      if (p > 0.9) { fire('quota', { pct: p, full: true }); return false; }
      if (p > 0.6) { fire('quota', { pct: p, full: false }); }
      return true;
    });
  }
  function isMemMode() { return memMode; }
  function dbName() { return DB; }

  return {
    open: open,
    kvGet: kvGet, kvSet: kvSet, kvDel: kvDel, kvKeys: kvKeys,
    list: list, getMeta: getMeta,
    putRecord: putRecord, getRecord: getRecord,
    putHandles: putHandles, getHandles: getHandles,
    putBlob: putBlob, getBlob: getBlob,
    putSeg: putSeg, getSeg: getSeg, listSegKeys: listSegKeys,
    deleteDataset: deleteDataset,
    estimate: estimate, checkQuota: checkQuota,
    on: on, fire: fire,
    isMemMode: isMemMode,
    hasIDB: HAS_IDB,
    dbName: dbName,
    _mem: mem
  };
});
