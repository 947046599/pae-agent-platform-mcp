;(function () {
  "use strict";
  if (window.__paeLocalPageBridgeStarted) return;
  try {
    if (window.parent !== window && new URLSearchParams(window.location.search).get("embed") === "1") return;
  } catch (e) {
    return;
  }
  window.__paeLocalPageBridgeStarted = true;

  var PAGE_IDS = {
    "kv-calculator": 1,
    "vllm-scheduler": 1,
    "host-analysis": 1,
    "workload-analysis": 1,
    "vllm-model-visualize": 1,
    "community-daily": 1,
    "guide": 1,
    "model-structure": 1,
    "usage-guide": 1
  };
  var tabId = randomTabId();
  var sequence = 0;
  var previous = "";
  var activateNext = true;

  function randomTabId() {
    var bytes = new Uint8Array(16);
    if (window.crypto && crypto.getRandomValues) crypto.getRandomValues(bytes);
    else for (var i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
    return Array.prototype.map.call(bytes, function (b) { return b.toString(16).padStart(2, "0"); }).join("");
  }

  function currentPage() {
    var hash = String(location.hash || "").replace(/^#/, "");
    return PAGE_IDS[hash] ? hash : "workbench";
  }

  function groupMeta() {
    try {
      var group = window.PA && window.PA.group;
      return group && typeof group.snapshotMeta === "function" ? group.snapshotMeta() || {} : {};
    } catch (e) {
      return {};
    }
  }

  function query(id, method, args) {
    try {
      var api = window.PA && window.PA.query && window.PA.query.get(id);
      return api && typeof api[method] === "function" ? api[method](args) : null;
    } catch (e) {
      return null;
    }
  }

  function kvState() {
    var ctx = query("memory", "get_context");
    if (!ctx || ctx.error) return { ready: false, params: {}, result: null };
    var params = {};
    ["model", "weight_repo", "quantization", "device_type", "kv_cache_dtype",
      "num_npus", "tp", "input_len", "output_len"].forEach(function (key) {
      if (ctx[key] != null) params[key] = ctx[key];
    });
    var result = null;
    if (ctx.hasResult) {
      var estimated = query("memory", "estimate", {});
      if (estimated && estimated.ok && !estimated.error) result = estimated;
    }
    return { ready: !!result, params: params, result: result };
  }

  function schedulerState() {
    var ctx = query("scheduler", "get_context");
    if (!ctx || ctx.error) return { ready: false, params: {}, result: null };
    return {
      ready: !!ctx.ready,
      dataset: ctx.dataset || null,
      params: ctx.params || {},
      result: ctx.metrics || null,
    };
  }

  function hostState() {
    var ctx = query("hostcpu", "get_context");
    if (!ctx || !ctx.ready) return { ready: false, params: {}, result: null };
    var selected = ctx.selected || null;
    return {
      ready: true,
      params: {
        file: ctx.file || null,
        format: ctx.format || null,
        thread: selected && selected.comm || null,
        threadCount: ctx.summary && ctx.summary.threadCount || null,
      },
      result: ctx.summary || null,
    };
  }

  function workloadState() {
    var overview = query("profiling", "get_overview", {});
    if (!overview || overview.error) return { ready: false, params: {}, result: null };
    return {
      ready: true,
      params: {
        dataset: overview.name || null,
        model: overview.model || null,
        cards: Array.isArray(overview.cards) ? overview.cards.length : null,
        cardKey: overview.defaultCard && overview.defaultCard.key || null,
        scope: overview.currentScope || null,
      },
      result: null,
    };
  }

  function pageState(page, meta) {
    if (page === "workbench") {
      return {
        ready: !!meta.group_id,
        name: meta.group_name || null,
        mounts: meta.members || {},
      };
    }
    if (page === "kv-calculator") return kvState();
    if (page === "vllm-scheduler") return schedulerState();
    if (page === "host-analysis") return hostState();
    if (page === "workload-analysis") return workloadState();
    return { ready: true, params: {}, result: null };
  }

  function publish(activate) {
    var meta = groupMeta();
    var page = currentPage();
    var state = pageState(page, meta);
    var snapshot = {
      tab_id: tabId,
      sequence: ++sequence,
      page: page,
      group: typeof meta.group_id === "string" ? meta.group_id : null,
      visible: !document.hidden,
      activate: activate === true || activateNext,
      page_state: state,
    };
    if (activate === true) activateNext = false;
    var digest = JSON.stringify(snapshot.page_state) + "|" + page + "|" + snapshot.group + "|" + snapshot.visible;
    if (digest === previous && activate !== true) return;
    previous = digest;
    fetch("/local-api/context", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(snapshot),
      keepalive: true,
    }).catch(function () {});
  }

  window.addEventListener("hashchange", function () { publish(true); });
  window.addEventListener("focus", function () { publish(true); });
  document.addEventListener("pointerdown", function () { publish(true); }, { capture: true });
  document.addEventListener("visibilitychange", function () { publish(!document.hidden); });
  setInterval(function () { publish(false); }, 3000);
  setTimeout(function () { publish(true); }, 500);
})();
