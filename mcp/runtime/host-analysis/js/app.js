/* Host analysis page: open a local trace, parse in the browser, render. No upload. */
(function (global) {
  "use strict";

  var F = global.HA.format;
  var C = global.HA.charts;
  var ZERO = {
    runningUs: 0, sleepingUs: 0, runnableUs: 0,
    preemptUs: 0, preemptCount: 0, preemptPct: 0,
    resourceUs: 0, resourceCount: 0, resourcePct: 0,
    irqUs: 0, irqCount: 0, irqPct: 0,
    switches: 0, migrations: 0,
  };
  var FIELDS = [
    { id: "preemptUs", label: "被抢占时间", cls: "preempt", kind: "dur",
      help: "prev_state=R 被其它线程切走后、再次上 CPU 前的等待时长。" },
    { id: "preemptCount", label: "被抢占次数", cls: "preempt", kind: "int",
      help: "因被抢占（prev_state=R）而切出的次数。" },
    { id: "preemptPct", label: "被抢占百分比", cls: "preempt", kind: "pct",
      help: "被抢占时间相对本 pid 运行时长。运行满 10 ms 且大于 5% 视为存在性能问题，大于 10% 更严重；运行不足 10 ms 不评为瓶颈。" },
    { id: "resourceUs", label: "资源等待时间", cls: "resource", kind: "dur",
      help: "prev_state=D（不可中断睡眠）离开 CPU 后、被 wakeup 前的时长。" },
    { id: "resourceCount", label: "资源等待次数", cls: "resource", kind: "int",
      help: "进入 D 状态（资源等待）的次数。" },
    { id: "resourcePct", label: "资源等待百分比", cls: "resource", kind: "pct",
      help: "资源等待时间相对本 pid 运行时长。运行满 10 ms 且大于 5% 视为存在性能问题，大于 10% 更严重；运行不足 10 ms 不评为瓶颈。" },
    { id: "irqUs", label: "被中断时间", cls: "irq", kind: "dur",
      help: "该线程在 CPU 上时被硬中断 / 软中断占用的时长。" },
    { id: "irqCount", label: "被中断次数", cls: "irq", kind: "int",
      help: "该线程在 CPU 上时遇到的硬中断 / 软中断次数。" },
    { id: "irqPct", label: "被中断百分比", cls: "irq", kind: "pct",
      help: "被中断时间相对本 pid 运行时长。运行满 10 ms 且大于 5% 视为存在性能问题，大于 10% 更严重；运行不足 10 ms 不评为瓶颈。" },
    { id: "runningUs", label: "运行时间", cls: "", kind: "dur",
      help: "实际占用 CPU 的时长（不含 idle / swapper）。" },
    { id: "sleepingUs", label: "睡眠时间", cls: "", kind: "dur",
      help: "可中断睡眠等睡眠态等待时长（不含 D 状态）。" },
    { id: "runnableUs", label: "可执行时间", cls: "", kind: "dur",
      help: "已唤醒或被抢占后仍在 runqueue、尚未上 CPU 的时长。" },
    { id: "switches", label: "上下文切换次数", cls: "", kind: "int",
      help: "该 pid 作为 prev 被 sched_switch 切出的次数。" },
    { id: "migrations", label: "CPU 间迁移次数", cls: "", kind: "int",
      help: "sched_migrate_task 或跨核上线的次数。" },
  ];
  var CHART_PANELS = [
    { field: "preemptCount", title: "被抢占次数", ylabel: "次数", ms: false },
    { field: "preemptUs", title: "被抢占时间(ms)", ylabel: "时间(ms)", ms: true },
    { field: "resourceCount", title: "资源等待次数", ylabel: "次数", ms: false },
    { field: "resourceUs", title: "资源等待时间(ms)", ylabel: "时间(ms)", ms: true },
    { field: "migrations", title: "CPU 间迁移次数", ylabel: "次数", ms: false },
    { field: "irqUs", title: "被中断时间(ms)", ylabel: "时间(ms)", ms: true },
  ];
  var NOISE = [
    { id: "kworker", label: "kworker", re: /^kworker/i },
    { id: "ksoftirqd", label: "ksoftirqd", re: /^ksoftirqd/i },
    { id: "migration", label: "migration", re: /^migration(\/|$)/i },
    { id: "irq", label: "irq / sirq", re: /^(irq\/|sirq-|irq_)/i },
    { id: "watchdog", label: "watchdog", re: /^(nmi_)?watchdog(\/\d+|$)/i },
    { id: "rcu", label: "rcu", re: /^rcu_/i },
    { id: "kmm", label: "kswapd / kcompactd", re: /^(kswapd|kcompactd)/i },
    { id: "jbd", label: "jbd2 / ext4", re: /^(jbd2|ext4)/i },
  ];
  // Linux comm 最长 15 字。vllm-ascend 相关：含 vllm/ZMQbg/hccl/hccn/npu/RT_RECYCLE/MONITOR/Plog/hccp；
  // 以及 WatchdogMonitor、AtraceMonitor、PlogFlush、python3、acl_thread、release_thread、
  // CaffeTaskThread、adx_data_dump_t、TraceClientRecv、REPORT_RAS；首字母为 dev。
  var VLLM_SUB_RE = /vllm|zmqbg|hccl|hccn|npu|rt_recycle|monitor|plog|hccp/i;
  var VLLM_NAME_RE = /watchdogmonitor|atracemonitor|plogflush|python3|acl_thread|release_thread|caffetaskthread|adx_data_dump|traceclientrecv|report_ras/i;
  var VLLM_HELP = [
    { name: "含 vllm", mean: "vLLM 引擎、API、调度或 worker 线程，负责请求调度与推理主路径。" },
    { name: "ZMQbg", mean: "vLLM 进程之间用 ZeroMQ 传消息时的后台 IO 线程。" },
    { name: "python3", mean: "vLLM 所在 Python 进程的主线程，也可能是其它应用启动后的主线程。" },
    { name: "acl_thread", mean: "CANN ACL 运行时线程，向 NPU 下发任务并等待完成。分析瓶颈时优先看它。" },
    { name: "release_thread", mean: "ACL 运行时里释放已完成任务、流和事件的线程。分析瓶颈时优先看它。" },
    { name: "RT_RECYCLE", mean: "Runtime 回收线程，回收已经结束的 stream / task 资源。分析瓶颈时优先看它。" },
    { name: "dev 开头", mean: "按设备编号的提交队列线程，如 dev0_sq_task～dev7_sq_task，把任务送进对应 NPU。它在设备上等待时的资源等待不作为性能瓶颈。" },
    { name: "含 hccl", mean: "HCCL 集合通信线程，做 AllReduce、AllGather 等多卡同步。" },
    { name: "含 hccp", mean: "HCCL 控制面通信线程，负责建链和通信控制，不是数据面搬运本身。" },
    { name: "含 hccn", mean: "NPU 互联（HCCS / RoCE）在主机侧的通信线程。" },
    { name: "含 npu", mean: "与 NPU 设备交互的主机侧线程。" },
    { name: "CaffeTaskThread", mean: "CANN 图引擎执行 Host / AICPU 类任务的线程，名字来自早期图引擎。" },
    { name: "含 MONITOR", mean: "CANN 监控线程，例如 TS_MONITOR，观察设备任务调度是否正常。" },
    { name: "WatchdogMonitor", mean: "进程和设备健康看门狗，超时或异常时上报。" },
    { name: "AtraceMonitor", mean: "Ascend trace 采集的监控线程，给性能打点用，平时不应占很多 CPU。" },
    { name: "含 Plog / PlogFlush", mean: "CANN plog 日志的写入和刷盘线程。" },
    { name: "adx_data_dump_t", mean: "ADX 算子数据导出线程。Linux 线程名最长 15 字，所以完整名被截成这样。" },
    { name: "TraceClientRecv", mean: "Profiling trace 客户端的接收线程，把采集数据收回主机。" },
    { name: "REPORT_RAS", mean: "上报 RAS 硬件故障（可靠性、可用性、可服务性）的线程。" },
  ];
  var state = {
    result: null,
    selected: 0,
    busy: false,
    fileName: "",
    cpuFilter: "all",
    chartPage: 0,
    sortKey: "runningUs",
    visible: FIELDS.reduce(function (acc, f) { acc[f.id] = true; return acc; }, {}),
    listLimit: "all",
    nameQuery: "",
    hiddenNoise: {},
    customExclude: "",
    hiddenComms: {},
    onlyVllm: true,
  };
  var MIN_RUN_US = 10000;

  function el(id) { return document.getElementById(id); }

  function toast(msg, kind) {
    var box = el("toasts");
    if (!box) return;
    var n = document.createElement("div");
    n.className = "toast" + (kind ? " " + kind : "");
    n.textContent = msg;
    box.appendChild(n);
    setTimeout(function () { n.remove(); }, 3200);
  }

  var busyDepth = 0;

  function paintBusy(on, msg) {
    var bar = el("statusbar");
    var zone = el("dropzone");
    var prog = el("heroProg");
    var text = msg || state.busyMsg || "解析中…";
    if (bar) {
      if (on) {
        bar.className = "show";
        bar.innerHTML = '<span class="spin"></span> ' + F.esc(text);
      } else if (!bar.classList.contains("bad")) {
        bar.className = "";
        bar.textContent = "";
      }
    }
    if (prog) {
      prog.hidden = !on;
      prog.innerHTML = on ? '<span class="spin"></span> ' + F.esc(text) : "";
    }
    if (zone) zone.classList.toggle("is-busy", !!on);
    if (el("btnPick")) el("btnPick").setAttribute("aria-disabled", on ? "true" : "false");
  }

  function setBusy(on, msg) {
    if (on) {
      busyDepth += 1;
      state.busy = true;
      state.busyMsg = msg || state.busyMsg || "解析中…";
      paintBusy(true, state.busyMsg);
      return;
    }
    busyDepth = Math.max(0, busyDepth - 1);
    if (busyDepth === 0) {
      state.busy = false;
      state.busyMsg = "";
      paintBusy(false);
    }
  }

  function waitPaint() {
    return new Promise(function (res) {
      requestAnimationFrame(function () {
        requestAnimationFrame(function () { setTimeout(res, 40); });
      });
    });
  }

  function showError(msg) {
    var bar = el("statusbar");
    bar.className = "show bad";
    bar.textContent = msg;
  }

  function visibleFields() {
    return FIELDS.filter(function (f) { return state.visible[f.id]; });
  }

  function sortBtn(id) {
    return '<button type="button" class="sort-btn' + (state.sortKey === id ? " on" : "") +
      '" data-sort="' + id + '" title="按此字段从大到小排序">↓</button>';
  }

  function helpMark(text) {
    if (!text) return "";
    return '<span class="q" tabindex="0" title="' + F.esc(text) + '">?</span>';
  }

  function pidView(p) {
    if (!p) return Object.assign({ pid: 0, cpus: [] }, ZERO);
    if (state.cpuFilter === "all") return p;
    var b = (p.byCpu || {})[String(state.cpuFilter)];
    if (!b) return Object.assign({
      pid: p.pid, tid: p.tid, comm: p.comm, cpus: p.cpus, preemptBy: p.preemptBy, irqBy: p.irqBy,
    }, ZERO);
    return Object.assign({}, p, b);
  }

  function sumPids(pids) {
    var acc = Object.assign({}, ZERO);
    (pids || []).forEach(function (p) {
      var v = pidView(p);
      Object.keys(ZERO).forEach(function (k) {
        acc[k] += Number(v[k]) || 0;
      });
    });
    acc.preemptPct = acc.runningUs > 0 ? (100 * acc.preemptUs / acc.runningUs) : 0;
    acc.resourcePct = acc.runningUs > 0 ? (100 * acc.resourceUs / acc.runningUs) : 0;
    acc.irqPct = acc.runningUs > 0 ? (100 * acc.irqUs / acc.runningUs) : 0;
    return acc;
  }

  function pidOnCpu(p) {
    if (state.cpuFilter === "all") return true;
    var b = (p && p.byCpu || {})[String(state.cpuFilter)];
    return !!(b && (Number(b.runningUs) || 0) > 0);
  }

  function shownPids(pids) {
    return sortedPids((pids || []).filter(pidOnCpu));
  }

  function isEligibleRun(p) {
    return (Number(p && p.runningUs) || 0) >= MIN_RUN_US;
  }

  function pctHi(n, p) {
    if (p && !isEligibleRun(p)) return "";
    n = Number(n) || 0;
    if (n > 10) return " hi-red";
    if (n > 5) return " hi-blue";
    return "";
  }

  function pctTitle(n, p) {
    if (p && !isEligibleRun(p)) {
      return "运行不足 10 ms，占比会因分母过小失真，不评为瓶颈";
    }
    n = Number(n) || 0;
    if (n > 10) return "运行满 10 ms 且占比大于 10%，存在较严重的性能问题";
    if (n > 5) return "运行满 10 ms 且占比大于 5%，存在性能问题";
    return "";
  }

  function isVllmComm(comm) {
    var s = String(comm || "");
    if (!s) return false;
    if (/^dev/i.test(s)) return true;
    return VLLM_SUB_RE.test(s) || VLLM_NAME_RE.test(s);
  }

  function hasVllmThreads() {
    var all = (state.result && state.result.threads) || [];
    return all.some(function (t) { return isVllmComm(t.comm); });
  }

  function vllmFocusOn() {
    return !!state.onlyVllm && hasVllmThreads();
  }

  function fmtField(field, p) {
    var n = p[field.id];
    if (field.kind === "dur") return F.fmtDur(n);
    if (field.kind === "pct") return F.fmtPct(n);
    return F.fmtInt(n);
  }

  function pidHead() {
    var html = '<div class="metric pid"><span class="k">pid</span>' +
      helpMark("该线程的 tid。把鼠标放到数值上可看该 pid 出现过的 CPU。") +
      sortBtn("pid") + "</div>";
    html += '<div class="metric comm"><span class="k">线程名称</span>' +
      helpMark("该 pid 的 comm（Linux 线程名，最长 15 字）。") +
      sortBtn("comm") + "</div>";
    visibleFields().forEach(function (f) {
      html += '<div class="metric ' + f.cls + '"><span class="k">' + F.esc(f.label) + "</span>" +
        helpMark(f.help) + sortBtn(f.id) + "</div>";
    });
    return '<div class="pid-row pid-head">' + html + "</div>";
  }

  function pidRow(raw) {
    var p = pidView(raw);
    var cpuHint = state.cpuFilter === "all"
      ? (raw.cpus && raw.cpus.length ? "出现过 CPU " + raw.cpus.join(",") : "")
      : "当前 CPU " + state.cpuFilter;
    var comm = p.comm || (currentThread() && currentThread().comm) || "";
    var html = '<div class="metric pid" title="' + F.esc(cpuHint) + '"><div class="v">' + p.pid + "</div></div>";
    html += '<div class="metric comm" title="' + F.esc(comm) + '"><div class="v">' + F.esc(comm) + "</div></div>";
    visibleFields().forEach(function (f) {
      var hi = f.kind === "pct" ? pctHi(p[f.id], p) : "";
      var tip = f.kind === "pct" ? pctTitle(p[f.id], p) : "";
      html += '<div class="metric ' + f.cls + '"><div class="v' + hi + '"' +
        (tip ? ' title="' + F.esc(tip) + '"' : "") + ">" + fmtField(f, p) + "</div></div>";
    });
    return '<div class="pid-row">' + html + "</div>";
  }

  function renderPidTable(pids) {
    var box = el("pidRows");
    if (!box) return;
    box.style.setProperty("--pid-cols", String(visibleFields().length));
    box.innerHTML = '<div class="pid-table">' + pidHead() + shownPids(pids || []).map(pidRow).join("") + "</div>";
  }

  function currentThread() {
    var threads = (state.result && state.result.threads) || [];
    return threads[state.selected] || null;
  }

  function listCpus() {
    var set = {};
    var t = currentThread();
    (t && t.pids ? t.pids : []).forEach(function (p) {
      (p.cpus || []).forEach(function (c) { set[c] = 1; });
      Object.keys(p.byCpu || {}).forEach(function (c) { set[c] = 1; });
    });
    return Object.keys(set).map(Number).filter(function (n) { return isFinite(n); }).sort(function (a, b) { return a - b; });
  }

  function sortValue(raw, key) {
    if (key === "pid") return Number(raw.pid) || 0;
    if (key === "comm") return String((raw && raw.comm) || (pidView(raw).comm) || "");
    var v = pidView(raw);
    return Number(v[key]) || 0;
  }

  function sortedPids(pids) {
    var key = state.sortKey || "runningUs";
    return (pids || []).slice().sort(function (a, b) {
      if (key === "comm") {
        var d = String(sortValue(a, key)).localeCompare(String(sortValue(b, key)), "en");
        if (d) return d;
        return (Number(a.pid) || 0) - (Number(b.pid) || 0);
      }
      var d = sortValue(b, key) - sortValue(a, key);
      if (d) return d;
      return (Number(a.pid) || 0) - (Number(b.pid) || 0);
    });
  }

  function visibleCount() {
    return FIELDS.reduce(function (n, f) { return n + (state.visible[f.id] ? 1 : 0); }, 0);
  }

  function fillFieldMenu() {
    var menu = el("fieldMenu");
    if (!menu) return;
    var rows = FIELDS.map(function (f) {
      return '<label><input type="checkbox" data-field="' + f.id + '"' +
        (state.visible[f.id] ? " checked" : "") + "> " + F.esc(f.label) + "</label>";
    }).join("");
    menu.innerHTML =
      '<div class="fm-actions">' +
        '<button type="button" id="btnFieldsAll">全选</button>' +
        '<button type="button" id="btnFieldsNone">清空</button>' +
      "</div>" + rows;
    menu.querySelectorAll("input[data-field]").forEach(function (box) {
      box.addEventListener("change", function () {
        state.visible[box.getAttribute("data-field")] = box.checked;
        if (visibleCount() === 0) {
          box.checked = true;
          state.visible[box.getAttribute("data-field")] = true;
          toast("至少保留一个字段", "err");
          return;
        }
        renderDetail();
        renderCharts();
      });
    });
    var allBtn = el("btnFieldsAll");
    if (allBtn) allBtn.addEventListener("click", function () {
      FIELDS.forEach(function (f) { state.visible[f.id] = true; });
      fillFieldMenu();
      renderDetail();
      renderCharts();
    });
    el("btnFieldsNone").addEventListener("click", function () {
      FIELDS.forEach(function (f) { state.visible[f.id] = false; });
      state.visible.runningUs = true;
      fillFieldMenu();
      renderDetail();
      renderCharts();
    });
  }

  function updateFieldHint() {
    var hint = el("fieldHint");
    if (!hint) return;
    var n = visibleCount();
    hint.textContent = "显示 " + n + "/" + FIELDS.length + " 字段";
  }

  function fillCpuSel() {
    var sel = el("cpuSel");
    if (!sel) return;
    var cpus = listCpus();
    var cur = state.cpuFilter || "all";
    var html = '<option value="all">全部核（统合）</option>';
    cpus.forEach(function (c) {
      html += '<option value="' + c + '">CPU ' + c + "</option>";
    });
    sel.innerHTML = html;
    if (cur !== "all" && cpus.indexOf(Number(cur)) < 0) cur = "all";
    sel.value = String(cur);
    state.cpuFilter = sel.value;
  }

  function threadVisible(t) {
    var comm = String((t && t.comm) || "");
    if (state.hiddenComms[comm]) return false;
    if (vllmFocusOn() && !isVllmComm(comm)) return false;
    var q = (state.nameQuery || "").trim().toLowerCase();
    if (q && comm.toLowerCase().indexOf(q) < 0) return false;
    var i;
    if (!isVllmComm(comm)) {
      for (i = 0; i < NOISE.length; i++) {
        if (state.hiddenNoise[NOISE[i].id] && NOISE[i].re.test(comm)) return false;
      }
    }
    var parts = String(state.customExclude || "").split(/[,，\s]+/).filter(Boolean);
    for (i = 0; i < parts.length; i++) {
      if (comm.toLowerCase().indexOf(parts[i].toLowerCase()) >= 0) return false;
    }
    return true;
  }

  function listedThreads() {
    var all = (state.result && state.result.threads) || [];
    var vis = [];
    all.forEach(function (t, i) {
      if (threadVisible(t)) vis.push({ t: t, i: i });
    });
    if (state.listLimit && state.listLimit !== "all") {
      vis = vis.slice(0, Math.max(1, Number(state.listLimit) || vis.length));
    }
    return vis;
  }

  function hiddenCount() {
    var all = (state.result && state.result.threads) || [];
    var n = 0;
    all.forEach(function (t) { if (!threadVisible(t)) n += 1; });
    return n;
  }

  function ensureSelection() {
    var vis = listedThreads();
    if (!vis.length) return false;
    var ok = vis.some(function (x) { return x.i === state.selected; });
    if (!ok) {
      state.selected = vis[0].i;
      state.chartPage = 0;
    }
    return true;
  }

  function fillVllmHelp() {
    var box = el("vllmHelp");
    if (!box || box.getAttribute("data-filled")) return;
    box.setAttribute("data-filled", "1");
    box.innerHTML =
      '<div class="vllm-help-head"><b>vllm-ascend 相关线程</b>' +
        '<button type="button" id="btnVllmHelpClose">关闭</button></div>' +
      '<p>左侧默认按下面这些名字筛选。匹配不区分大小写；线程名最长 15 个字符。</p>' +
      "<dl>" + VLLM_HELP.map(function (row) {
        return "<dt>" + F.esc(row.name) + "</dt><dd>" + F.esc(row.mean) + "</dd>";
      }).join("") + "</dl>";
    var closeBtn = el("btnVllmHelpClose");
    if (closeBtn) closeBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      box.hidden = true;
    });
  }

  function fillNoiseMenu() {
    var menu = el("noiseMenu");
    if (!menu) return;
    menu.innerHTML =
      '<label class="fm-focus"><input type="checkbox" id="chkOnlyVllm"' +
        (state.onlyVllm ? " checked" : "") + "> 仅显示 vllm-ascend 相关</label>" +
      '<div class="fm-actions">' +
        '<button type="button" id="btnNoiseKernel">隐藏常见内核线程</button>' +
        '<button type="button" id="btnNoiseClear">显示全部</button>' +
      "</div>" +
      '<div class="fm-custom">自定义排除（逗号分隔）' +
        '<input id="customExclude" type="text" placeholder="如 kworker,migration" value="' +
        F.esc(state.customExclude) + '">' +
      "</div>";
    var focusBox = el("chkOnlyVllm");
    if (focusBox) {
      focusBox.addEventListener("change", function () {
        state.onlyVllm = focusBox.checked;
        applyThreadFilter();
      });
    }
    el("btnNoiseKernel").addEventListener("click", function () {
      NOISE.forEach(function (n) { state.hiddenNoise[n.id] = true; });
      fillNoiseMenu();
      applyThreadFilter();
    });
    el("btnNoiseClear").addEventListener("click", function () {
      state.hiddenNoise = {};
      state.customExclude = "";
      state.hiddenComms = {};
      fillNoiseMenu();
      applyThreadFilter();
    });
    el("customExclude").addEventListener("change", function () {
      state.customExclude = el("customExclude").value || "";
      applyThreadFilter();
    });
    el("customExclude").addEventListener("keydown", function (e) {
      if (e.key === "Enter") {
        state.customExclude = el("customExclude").value || "";
        applyThreadFilter();
      }
    });
  }

  function applyThreadFilter() {
    var ok = ensureSelection();
    renderList();
    if (!ok) {
      el("threadTitle").textContent = "无线程可显示";
      el("threadSub").textContent = state.onlyVllm ? "请调整筛选，或取消「仅 vllm-ascend」" : "请调整筛选";
      el("pidRows").innerHTML = "";
      var box = el("chartPid") && el("chartPid").closest(".chart-box");
      if (box) box.style.display = "none";
      return;
    }
    renderDetail();
    renderCharts();
  }

  function renderList() {
    var box = el("threadList");
    var all = (state.result && state.result.threads) || [];
    var shown = listedThreads();
    var hid = hiddenCount();
    var title = el("listTitle");
    if (title) title.textContent = vllmFocusOn() ? "vllm-ascend 线程" : "全部线程";
    var meta = el("listMeta");
    if (meta) {
      var extra = "";
      if (vllmFocusOn()) extra = " · 已隐藏其它";
      else if (state.onlyVllm && all.length) extra = " · 无 vllm-ascend，已显示全部";
      meta.textContent = shown.length + " / " + all.length +
        (hid ? " · 已筛 " + hid : "") + extra;
    }
    if (!shown.length) {
      box.innerHTML = '<div class="t-item"><div class="nm">没有匹配的线程</div>' +
        (state.onlyVllm ? '<div class="meta">可在筛选中取消「仅 vllm-ascend」</div>' : "") +
        "</div>";
      return;
    }
    box.innerHTML = shown.map(function (row) {
      var t = row.t;
      return '<div class="t-item' + (row.i === state.selected ? " on" : "") + '" data-i="' + row.i + '">' +
        '<div class="nm" title="' + F.esc(t.comm) + '">' + F.esc(t.comm) + "</div>" +
        '<div class="meta">#' + t.rank + " · " + F.fmtDur(t.runningUs) + " · " + t.pidCount + " pid</div>" +
        '<button type="button" class="t-hide" data-hide="' + F.esc(t.comm) + '" title="隐藏此线程">×</button>' +
        "</div>";
    }).join("");
    box.querySelectorAll(".t-item").forEach(function (node) {
      node.addEventListener("click", function () {
        selectThread(Number(node.getAttribute("data-i")));
      });
    });
    box.querySelectorAll(".t-hide").forEach(function (btn) {
      btn.addEventListener("click", function (e) {
        e.stopPropagation();
        var comm = btn.getAttribute("data-hide");
        if (comm) state.hiddenComms[comm] = true;
        applyThreadFilter();
      });
    });
  }

  function renderDetail() {
    var threads = (state.result && state.result.threads) || [];
    var t = threads[state.selected];
    if (!t) return;
    fillCpuSel();
    var tot = sumPids((t.pids || []).filter(pidOnCpu));
    state.contextTotals = tot;
    var cpuLab = state.cpuFilter === "all" ? "全部核" : ("CPU " + state.cpuFilter);
    el("threadTitle").textContent = t.comm + "（详细信息）";
    el("threadSub").textContent = cpuLab + " · 运行 " + F.fmtDur(tot.runningUs) +
      " · 切换 " + F.fmtInt(tot.switches) + " · 迁移 " + F.fmtInt(tot.migrations);
    renderPidTable(t.pids || []);
    updateFieldHint();
    global.HA.timeline.update(state.result, t, state.cpuFilter);
    var s = state.result.summary || {};
    el("summbar").innerHTML =
      kv("格式", state.result.format) +
      kv("时长", F.fmtDur(s.durationUs)) +
      kv("CPU", String(s.cpuCount || 0)) +
      kv("事件", F.fmtInt(s.parsedEvents || s.eventCount)) +
      kv("线程", String(s.threadCount || 0));
    var warn = (s.warnings || []).join("；");
    if (warn) {
      el("statusbar").className = "show";
      el("statusbar").textContent = warn;
    }
  }

  function kv(k, v) {
    return '<span class="kv"><span class="k">' + F.esc(k) + '</span><span class="v">' + F.esc(v) + "</span></span>";
  }

  function usToMs(us) {
    return (Number(us) || 0) / 1000;
  }

  function renderCharts() {
    var threads = (state.result && state.result.threads) || [];
    var t = threads[state.selected];
    if (!t) return;
    var pids = shownPids(t.pids || []);
    var pageSize = C.PAGE || 16;
    var pages = Math.max(1, Math.ceil(pids.length / pageSize) || 1);
    if (state.chartPage >= pages) state.chartPage = pages - 1;
    if (state.chartPage < 0) state.chartPage = 0;
    var slice = pids.slice(state.chartPage * pageSize, (state.chartPage + 1) * pageSize);
    var views = slice.map(pidView);
    var panels = CHART_PANELS.filter(function (panel) {
      return state.visible[panel.field];
    }).map(function (panel) {
      return {
        title: panel.title,
        ylabel: panel.ylabel,
        values: views.map(function (p) {
          return panel.ms ? usToMs(p[panel.field]) : (p[panel.field] || 0);
        }),
      };
    });
    var box = el("chartPid") && el("chartPid").closest(".chart-box");
    if (box) box.style.display = panels.length ? "" : "none";
    var pager = el("chartPager");
    var pageLab = el("chartPage");
    if (pager) pager.hidden = pages <= 1;
    if (pageLab) pageLab.textContent = (state.chartPage + 1) + "/" + pages;
    var title = t.comm + " - PID 指标 (" + (state.chartPage + 1) + "/" + pages + ")";
    el("chartTitle").textContent = title;
    var canvas = el("chartPid");
    if (!canvas || !panels.length) return;
    canvas.style.height = Math.max(180, 36 + panels.length * 168) + "px";
    C.pidMetrics(canvas, {
      title: title,
      labels: views.map(function (p) { return p.pid; }),
      panels: panels,
    });
  }

  function renderAll() {
    var has = Boolean(state.result && state.result.threads.length);
    el("hero").style.display = has ? "none" : "flex";
    el("app").classList.toggle("show", has);
    el("btnClear").disabled = !has;
    el("fileName").textContent = has ? state.fileName : "";
    if (!has) return;
    ensureSelection();
    renderList();
    renderDetail();
    renderCharts();
  }

  function selectThread(i) {
    var threads = (state.result && state.result.threads) || [];
    if (i < 0 || i >= threads.length) return;
    state.selected = i;
    state.chartPage = 0;
    renderList();
    renderDetail();
    renderCharts();
    var title = el("jumpBar");
    if (title && title.scrollIntoView) title.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  function applyParsed(data, fileName) {
    if (!data || data.ok === false || !data.threads || !data.threads.length) {
      throw new Error("未找到可展示的线程统计");
    }
    state.result = data;
    state.selected = 0;
    state.cpuFilter = "all";
    state.chartPage = 0;
    state.hiddenComms = {};
    state.fileName = fileName || data.file || "";
    el("statusbar").className = "";
    renderAll();
  }

  async function parseFile(file) {
    if (!file) return;
    if (state.busy) {
      toast(state.busyMsg || "正在处理上一份文件，请稍候", "err");
      return;
    }
    var lower = String(file.name || "").toLowerCase();
    if (/\.(xls|xlsb)$/.test(lower)) {
      showError("请另存为 .xlsx 或 .csv 后再导入。");
      toast("请改用 xlsx / csv", "err");
      return;
    }
    var mb = file.size ? (file.size / (1024 * 1024)).toFixed(1) : "?";
    var kind = /\.(xlsx|xlsm|csv)$/.test(lower) ? "解析表" : "Host trace";
    var msg = "正在本地解析" + kind + "「" + file.name + "」（" + mb + " MB），请稍候…";
    setBusy(true, msg);
    toast(msg, "ok");
    await waitPaint();
    try {
      var az = global.HA && global.HA.analyzer;
      if (!az || typeof az.analyzeFile !== "function") throw new Error("本地解析器未加载");
      var data = await az.analyzeFile(file, { topN: 50, timeline: true });
      applyParsed(data, file.name);
      toast("已在本地解析 " + file.name, "ok");
    } catch (err) {
      var em = (err && err.message) ? err.message : String(err);
      showError(em);
      toast("解析失败", "err");
    } finally {
      setBusy(false);
    }
  }

  function clearAll() {
    state.result = null;
    state.selected = 0;
    state.cpuFilter = "all";
    state.chartPage = 0;
    state.fileName = "";
    el("fileInput").value = "";
    el("statusbar").className = "";
    renderAll();
  }

  function bindDrop(node) {
    if (!node) return;
    node.addEventListener("dragover", function (e) { e.preventDefault(); node.classList.add("over"); });
    node.addEventListener("dragleave", function () { node.classList.remove("over"); });
    node.addEventListener("drop", function (e) {
      e.preventDefault();
      node.classList.remove("over");
      var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) parseFile(f);
    });
  }

  function on(id, ev, fn) {
    var n = el(id);
    if (n) n.addEventListener(ev, fn);
  }

  var started = false;

  function start() {
    if (started) return;
    started = true;
    global.HA.timeline.init();
    bindDrop(el("dropzone"));
    on("btnClear", "click", clearAll);
    ["fileInput", "fileDrop"].forEach(function (id) {
      on(id, "change", function (event) {
        var input = event.currentTarget;
        var file = input.files[0];
        input.value = "";
        if (file) parseFile(file);
      });
    });
    on("listLimit", "change", function () {
      state.listLimit = el("listLimit").value || "all";
      applyThreadFilter();
    });
    on("threadSearch", "input", function () {
      state.nameQuery = el("threadSearch").value || "";
      applyThreadFilter();
    });
    fillNoiseMenu();
    fillVllmHelp();
    on("btnHideNoise", "click", function (e) {
      e.stopPropagation();
      var menu = el("noiseMenu");
      var other = el("fieldMenu");
      var help = el("vllmHelp");
      if (other) other.hidden = true;
      if (help) help.hidden = true;
      menu.hidden = !menu.hidden;
    });
    on("btnVllmHelp", "click", function (e) {
      e.stopPropagation();
      var box = el("vllmHelp");
      var noise = el("noiseMenu");
      var fields = el("fieldMenu");
      if (noise) noise.hidden = true;
      if (fields) fields.hidden = true;
      if (!box) return;
      box.hidden = !box.hidden;
      if (!box.hidden && box.scrollIntoView) box.scrollIntoView({ block: "nearest" });
    });
    on("cpuSel", "change", function () {
      state.cpuFilter = el("cpuSel").value || "all";
      state.chartPage = 0;
      renderDetail();
      renderCharts();
    });
    fillFieldMenu();
    on("pidRows", "click", function (e) {
      var btn = e.target && e.target.closest ? e.target.closest("[data-sort]") : null;
      if (!btn) return;
      state.sortKey = btn.getAttribute("data-sort") || "runningUs";
      state.chartPage = 0;
      renderDetail();
      renderCharts();
    });
    on("btnFields", "click", function (e) {
      e.stopPropagation();
      var menu = el("fieldMenu");
      var other = el("noiseMenu");
      var help = el("vllmHelp");
      if (other) other.hidden = true;
      if (help) help.hidden = true;
      menu.hidden = !menu.hidden;
    });
    document.addEventListener("click", function (e) {
      ["fieldMenu", "noiseMenu"].forEach(function (id) {
        var menu = el(id);
        if (!menu || menu.hidden) return;
        var wrap = menu.closest(".field-wrap");
        if (wrap && wrap.contains(e.target)) return;
        menu.hidden = true;
      });
    });
    on("chartPrev", "click", function () {
      state.chartPage -= 1;
      renderCharts();
    });
    on("chartNext", "click", function () {
      state.chartPage += 1;
      renderCharts();
    });
    window.addEventListener("resize", function () {
      if (state.result) renderCharts();
    });
    var input = JSON.parse(el("host-input").textContent);
    if (input.result) applyParsed(input.result);
    else renderAll();
    if (input.warning) showError(input.warning);
  }

  global.paePageContext = function () {
    const trace = state.result;
    const thread = currentThread();
    const summary = trace?.summary;
    const ready = Boolean(trace && thread) && !state.busy;
    return { ready, params: {
      file: state.fileName, format: trace?.format, thread: thread?.comm, cpu: state.cpuFilter,
      sort: state.sortKey, chartPage: state.chartPage, threadCount: summary?.threadCount,
      onlyVllm: state.onlyVllm, timeline: Boolean(trace?.timeline),
    }, result: ready ? {
      ...state.contextTotals, threadCount: summary?.threadCount, pidCount: summary?.pidCount, durationUs: summary?.durationUs,
    } : null };
  };

  try { start(); } catch (error) {
    showError("打开 Host 分析失败：" + error.message);
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
