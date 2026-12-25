/* scanner.js — 导入目录识别与 rank 命名解析
 * 双挂载（window.PA.scanner / Node）；核心判定为纯函数，可在 Node 单测。
 *
 * 命名规范（需求 1.1）：dpX_ppX_tpX_dcpX_epX_rankX_<后缀>_ascend_pt
 * 形态判定：
 *   - 用户所选目录含 ≥2 个 rank 目录 → form 'run'（分卡 pp 对齐重建）
 *   - 直接子目录名为 ASCEND_PROFILER_OUTPUT → form 'whole'（目标是所选目录本身）
 *   - 否则看各子目录的直接子目录：任意一个是 ASCEND_PROFILER_OUTPUT 即可。
 *     恰好一个 → form 'whole'（目标是该子目录，不要求 rank 目录名）；
 *     多于一个 → form 'run'
 *   - 都不满足 → 错误（UI 原文提示「此份Profiling未解析，请解析后导入」）
 *
 * 浏览器文件句柄层：优先 File System Access API（HTTPS / localhost），
 * 否则回退 <input webkitdirectory>（普通 http://IP 部署也可用）。
 * Node 下仅纯函数可用。 */
(function (root, factory) {
  var api = factory();
  root.PA = root.PA || {};
  root.PA.scanner = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window
  : typeof self !== 'undefined' ? self
  : this,
function () {
  'use strict';

  var RANK_RE = /^dp(\d+)_pp(\d+)_tp(\d+)_dcp(\d+)_ep(\d+)_rank(\d+)_/;
  var ASCEND_DIR = 'ASCEND_PROFILER_OUTPUT';

  /** 目录名 → rank 并行参数。返回 {dp,pp,tp,dcp,ep,rn} 或 null */
  function parseRankName(name) {
    var m = RANK_RE.exec(String(name || ''));
    if (!m) return null;
    return { dp: +m[1], pp: +m[2], tp: +m[3], dcp: +m[4], ep: +m[5], rn: +m[6] };
  }

  function childHasAscend(entry) {
    return !!(entry && Array.isArray(entry.ascend) && entry.ascend.indexOf(ASCEND_DIR) >= 0);
  }

  /** 分类输入：所选目录的直接子项 [{name, isDir, ascend?}]（扫描由调用方完成）。
   * ascend 由 scanDir 填入：该子目录的直接子目录里出现 ASCEND_PROFILER_OUTPUT。
   * 返回：
   *   { form:'run',  ranks:[{name,rank}], wholeTarget:null }
   *   { form:'whole', ranks:[...]|[], wholeTarget:'.'|子目录名 }
   *   { form:null } — 无关目录 → 调用方按 ERR_MSG.notParsed 提示 */
  function classify(entries) {
    var out = { form: null, ranks: [], wholeTarget: null };
    if (!Array.isArray(entries)) return out;
    var dirs = entries.filter(function (e) { return e && e.isDir; });
    var onlyDirs = entries.length > 0 && entries.every(function (e) { return e && e.isDir; });
    var directAscend = dirs.some(function (d) { return d.name === ASCEND_DIR; });
    var ascendDirs = [];
    for (var i = 0; i < dirs.length; i++) {
      var r = parseRankName(dirs[i].name);
      if (r) out.ranks.push({ name: dirs[i].name, rank: r });
      if (onlyDirs && childHasAscend(dirs[i])) ascendDirs.push(dirs[i]);
    }
    if (out.ranks.length >= 2) {
      out.form = 'run'; // 分卡：以所选目录为根，逐 rank 子目录解析
    } else if (directAscend) {
      out.form = 'whole';
      out.wholeTarget = '.'; // 所选目录自身即 ASCEND 输出所在
    } else if (ascendDirs.length === 1) {
      // 子目录全是文件夹时，下一层有 ASCEND_PROFILER_OUTPUT 即可，不要求 rank 目录名
      out.form = 'whole';
      out.wholeTarget = ascendDirs[0].name;
    } else if (ascendDirs.length >= 2) {
      out.form = 'run';
      out.ranks = ascendDirs.map(function (d) {
        return { name: d.name, rank: parseRankName(d.name) };
      });
    }
    return out;
  }

  /** kernel 明细 CSV 模糊匹配（用户可能重命名导出文件，如 kernel_details_1024.csv）：
   *  文件名含 "kernel_detail"（大小写不敏感）即候选；多个候选按
   *  0 = 精确名 kernel_details.csv > 1 = *.csv 后缀 > 2 = 其他 排序，
   *  同级取字典序最小（结果确定）。无候选 → null。 */
  var KERNEL_CSV_TOKEN = 'kernel_detail';
  var KERNEL_CSV_NAME = 'kernel_details.csv';
  function pickKernelName(names) {
    var best = null, bestRank = 9;
    (names || []).forEach(function (n) {
      if (!n) return;
      var lc = String(n).toLowerCase();
      if (lc.indexOf(KERNEL_CSV_TOKEN) < 0) return;
      var rank = n === KERNEL_CSV_NAME ? 0 : (lc.slice(-4) === '.csv' ? 1 : 2);
      if (rank < bestRank || (rank === bestRank && n < best)) { best = n; bestRank = rank; }
    });
    return best;
  }

  /** rank 并行维度汇总（平台 embed / KV 计算器预填上下文用，纯函数可单测）。
   *  输入 rec.ranks（dataset 组装后的 [{key,dir,dp,pp,tp,dcp,ep,rn,…}]，
   *  兼容 classify 输出的 [{name, rank}] 原始形态）。目录坐标为 0 起索引：
   *  某轴「不同取值个数」即该轴并行规模（run 目录通常含完整并行组）；
   *  全部同值（含单卡 whole）→ 该轴 null（消费方按未知处理，不预填）。 */
  function summarizeParallel(ranks) {
    var out = { dp: null, tp: null, pp: null, ep: null };
    if (!ranks || !ranks.length) return out;
    var vals = { dp: {}, tp: {}, pp: {}, ep: {} };
    for (var i = 0; i < ranks.length; i++) {
      var c = ranks[i] && ranks[i].rank ? ranks[i].rank : ranks[i];
      if (!c) continue;
      vals.dp[c.dp || 0] = true; vals.tp[c.tp || 0] = true;
      vals.pp[c.pp || 0] = true; vals.ep[c.ep || 0] = true;
    }
    ['dp', 'tp', 'pp', 'ep'].forEach(function (a) {
      var n = Object.keys(vals[a]).length;
      if (n > 1) out[a] = n;
    });
    return out;
  }

  /** 导入对象必含 ASCEND_PROFILER_OUTPUT；精确错误码文案（UI 使用原文） */
  var ERR_MSG = {
    notParsed: '此份Profiling未解析，请解析后导入',
    noKernelCsv: '该目录缺少 kernel_detail*.csv，无法解析',
    noPermission: '无法读取目录（无权限）'
  };

  /* ================= 浏览器文件句柄层 =================
   * 仅浏览器：scanDir(dirHandle) → 复用 classify 的 entries 结构（带 ascend 检测）
   * pickAndScan()：选目录后扫描并分类（一次调用完成导入入口）
   * HTTP 非安全上下文没有 showDirectoryPicker，用 webkitdirectory 拼出同样的 handle 接口。 */
  function isHandleApi() {
    return typeof window !== 'undefined' && typeof window.showDirectoryPicker === 'function';
  }
  function handleError(e) {
    if (!e) return '未知错误';
    if (e.name === 'AbortError') return null; // 用户取消
    if (e.name === 'NotAllowedError' || e.name === 'SecurityError') return ERR_MSG.noPermission;
    if (e.name === 'NotFoundError') return ERR_MSG.notParsed;
    return (e.message || String(e));
  }
  function notFoundErr() {
    var e = new Error('NotFoundError');
    e.name = 'NotFoundError';
    return e;
  }
  function makeFileHandle(name, file) {
    return {
      name: name,
      kind: 'file',
      getFile: function () { return Promise.resolve(file); }
    };
  }
  function makeDirHandle(node) {
    return {
      name: node.name,
      kind: 'directory',
      values: async function* () {
        var i, k;
        var dirs = Object.keys(node.dirs).sort();
        for (i = 0; i < dirs.length; i++) {
          k = dirs[i];
          yield makeDirHandle(node.dirs[k]);
        }
        var files = Object.keys(node.files).sort();
        for (i = 0; i < files.length; i++) {
          k = files[i];
          yield makeFileHandle(k, node.files[k]);
        }
      },
      getDirectoryHandle: function (name) {
        if (!node.dirs[name]) return Promise.reject(notFoundErr());
        return Promise.resolve(makeDirHandle(node.dirs[name]));
      },
      getFileHandle: function (name) {
        if (!node.files[name]) return Promise.reject(notFoundErr());
        return Promise.resolve(makeFileHandle(name, node.files[name]));
      }
    };
  }
  /** FileList / 伪文件数组（webkitRelativePath）→ 与 DirectoryHandle 同形的根句柄 */
  function virtualRootFromFiles(fileList) {
    var root = { name: '', dirs: {}, files: {} };
    var n = fileList && fileList.length ? fileList.length : 0;
    var i, j, f, rel, parts, start, node, d, fname;
    for (i = 0; i < n; i++) {
      f = fileList[i];
      rel = (f && (f.webkitRelativePath || f.name)) || '';
      parts = String(rel).split(/[/\\]/).filter(Boolean);
      if (!parts.length) continue;
      if (!root.name) root.name = parts[0];
      start = parts[0] === root.name ? 1 : 0;
      node = root;
      for (j = start; j < parts.length - 1; j++) {
        d = parts[j];
        if (!node.dirs[d]) node.dirs[d] = { name: d, dirs: {}, files: {} };
        node = node.dirs[d];
      }
      fname = parts[parts.length - 1];
      node.files[fname] = f;
    }
    if (!root.name) root.name = 'profiling';
    return makeDirHandle(root);
  }
  function pickRootViaInput() {
    return new Promise(function (resolve, reject) {
      if (typeof document === 'undefined') {
        reject(new Error('当前环境无法选择文件夹'));
        return;
      }
      var input = document.createElement('input');
      input.type = 'file';
      input.multiple = true;
      input.setAttribute('webkitdirectory', '');
      input.setAttribute('directory', '');
      input.style.display = 'none';
      var done = false;
      function finish(fn, val) {
        if (done) return;
        done = true;
        input.removeEventListener('change', onChange);
        input.removeEventListener('cancel', onCancel);
        if (input.parentNode) input.parentNode.removeChild(input);
        fn(val);
      }
      function onCancel() {
        var e = new Error('AbortError');
        e.name = 'AbortError';
        finish(reject, e);
      }
      function onChange() {
        var files = input.files;
        if (!files || !files.length) {
          onCancel();
          return;
        }
        try { finish(resolve, virtualRootFromFiles(files)); }
        catch (err) { finish(reject, err); }
      }
      input.addEventListener('change', onChange);
      input.addEventListener('cancel', onCancel);
      document.documentElement.appendChild(input);
      input.click();
    });
  }

  /** 扫描目录直接子项；每项附带 isDir/handle；对 rank 目录探测其内 ASCEND */
  async function scanDir(dirHandle, depth, out) {
    out = out || [];
    if (depth <= 0) return out;
    var names = [];
    for await (const entry of dirHandle.values()) {
      if (entry.kind === 'directory') {
        var item = { name: entry.name, isDir: true, handle: entry, ascend: [] };
        names.push(item);
        out.push(item);
      } else {
        out.push({ name: entry.name, isDir: false, handle: entry });
      }
    }
    // 对目录项探测 ASCEND_PROFILER_OUTPUT（深度 ≤2）
    for (var i = 0; i < names.length && depth > 1; i++) {
      try {
        for await (const sub of names[i].handle.values()) {
          if (sub.kind === 'directory' && sub.name === ASCEND_DIR) {
            names[i].ascend.push(ASCEND_DIR);
            break;
          }
        }
      } catch (e) { /* 忽略无权限子目录 */ }
    }
    return out;
  }

  function pickRoot() {
    if (isHandleApi()) {
      return window.showDirectoryPicker({ mode: 'read', id: 'pa-prof-root' });
    }
    return pickRootViaInput();
  }

  async function pickAndScan() {
    var dir = await pickRoot();
    var entries = await scanDir(dir, 2, []);
    var cls = classify(entries);
    return { rootName: dir.name, rootHandle: dir, entries: entries, cls: cls };
  }

  return {
    RANK_RE: RANK_RE,
    ASCEND_DIR: ASCEND_DIR,
    ERR_MSG: ERR_MSG,
    KERNEL_CSV_TOKEN: KERNEL_CSV_TOKEN,
    pickKernelName: pickKernelName,
    parseRankName: parseRankName,
    classify: classify,
    summarizeParallel: summarizeParallel,
    scanDir: scanDir,
    virtualRootFromFiles: virtualRootFromFiles,
    pickRoot: pickRoot,
    pickAndScan: pickAndScan,
    isHandleApi: isHandleApi,
    handleError: handleError
  };
});
