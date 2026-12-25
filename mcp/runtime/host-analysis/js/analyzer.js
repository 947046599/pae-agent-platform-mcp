/* analyzer.js — Host CPU trace 浏览器本地解析。
 * 与 tools/trace_analyzer.py、table_io.py 同一口径：ftrace / perf script /
 * Chrome tracing JSON / gzip / zip，以及已解析的 csv / xlsx。
 * 文件留在本机，不上传。 */
(function (root, factory) {
  var api = factory();
  root.HA = root.HA || {};
  root.HA.analyzer = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var US = 1000000;
  var MAX_EVENTS = 20000000;
  var FTRACE_RE = /^\s*(?<comm>.*)-(?<pid>\d+)\s+\[(?<cpu>\d+)\]\s+(?:(?<flags>[dDhHNsZRp.+\s]{2,6})\s+)?(?<ts>\d+\.\d+):\s+(?<event>\S+):\s*(?<args>.*)$/;
  var PERF_RE = /^\s*(?<comm>.+?)\s+(?<pid>\d+)\s+\[(?<cpu>\d+)\]\s+(?<ts>\d+\.\d+):\s+(?<event>\S+):\s*(?<args>.*)$/;
  var BUCKET_US = ["running_us", "sleeping_us", "runnable_us", "preempt_us", "resource_us", "irq_us"];
  var BUCKET_N = ["preempt_count", "resource_count", "irq_count", "switches", "migrations"];
  var METRIC_KEYS = [
    "runningUs", "sleepingUs", "runnableUs",
    "preemptUs", "preemptCount", "preemptPct",
    "resourceUs", "resourceCount", "resourcePct",
    "irqUs", "irqCount", "irqPct",
    "switches", "migrations"
  ];
  var PID_COLS = ["comm", "pid", "cpu"].concat(METRIC_KEYS).concat(["irqBy", "preemptBy"]);
  var IRQ_COLS = ["comm", "pid", "irqName", "irqUs", "irqCount"];
  var ALIASES = {
    comm: ["comm", "线程", "线程名", "name", "task"],
    pid: ["pid", "tid"],
    cpu: ["cpu", "cpu_id", "核"],
    runningUs: ["runningus", "running_us", "运行时间"],
    sleepingUs: ["sleepingus", "sleeping_us", "睡眠时间"],
    runnableUs: ["runnableus", "runnable_us", "可执行时间"],
    preemptUs: ["preemptus", "preempt_us", "被抢占时间"],
    preemptCount: ["preemptcount", "preempt_count", "被抢占次数"],
    preemptPct: ["preemptpct", "preempt_pct", "被抢占百分比"],
    resourceUs: ["resourceus", "resource_us", "资源等待时间"],
    resourceCount: ["resourcecount", "resource_count", "资源等待次数"],
    resourcePct: ["resourcepct", "resource_pct", "资源等待百分比"],
    irqUs: ["irqus", "irq_us", "被中断时间"],
    irqCount: ["irqcount", "irq_count", "被中断次数"],
    irqPct: ["irqpct", "irq_pct", "被中断百分比"],
    switches: ["switches", "上下文切换次数"],
    migrations: ["migrations", "cpu 间迁移次数", "迁移次数"],
    irqBy: ["irqby", "中断明细", "主要中断"],
    preemptBy: ["preemptby", "抢占方", "主要抢占线程"],
    irqName: ["irqname", "irq_name", "中断名"]
  };

  function isIdle(comm, pid) {
    if (pid === 0) return true;
    var c = String(comm || "").trim();
    if (!c) return false;
    var low = c.toLowerCase();
    return low.indexOf("swapper") === 0 || low === "<idle>" || low === "idle";
  }

  function parseState(raw) {
    var s = String(raw || "").trim().replace(/^["']+|["']+$/g, "");
    if (!s) return "S";
    if (/^0[xX]/.test(s) || /^\d+$/.test(s)) {
      var n = /^0[xX]/.test(s) ? parseInt(s, 16) : parseInt(s, 10);
      if (isNaN(n)) return "S";
      if (n === 0) return "R";
      if (n & 2) return "D";
      if (n & 1) return "S";
      return "S";
    }
    if (s.indexOf("D") >= 0) return "D";
    if (s.charAt(0) === "R") return "R";
    if (s.indexOf("S") >= 0) return "S";
    return s.charAt(0) || "S";
  }

  function kv(args) {
    var out = {};
    var re = /([A-Za-z_]+)=([^\s]+)/g;
    var m;
    while ((m = re.exec(args || ""))) {
      out[m[1]] = m[2].replace(/^["']+|["']+$/g, "");
    }
    return out;
  }

  function irqName(args, iq, fallback) {
    if (iq && iq.name) return String(iq.name);
    var m = /\[action=([^\]]+)\]/.exec(args || "");
    if (m) return m[1];
    if (iq && iq.action) return String(iq.action).replace(/^\[|\]$/g, "");
    if (iq && iq.irq) return String(iq.irq);
    return fallback;
  }

  function intv(v, def) {
    if (def === undefined) def = 0;
    var n = parseInt(String(v == null ? "" : v).split(".")[0], 10);
    return isNaN(n) ? def : n;
  }

  function normEvent(name) {
    var n = String(name || "").trim().replace(/:$/, "");
    if (n.indexOf(":") >= 0) n = n.split(":").pop();
    return n;
  }

  function looksJson(text) {
    var s = String(text || "").replace(/^\uFEFF/, "").replace(/^[\t\r\n ]+/, "");
    return s.charAt(0) === "{" || s.charAt(0) === "[";
  }

  function splitLines(text) {
    var lines = String(text).split(/\r\n|\n|\r/);
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    return lines;
  }

  function pyRound(n, digits) {
    if (!isFinite(n)) return 0;
    var neg = n < 0;
    var x = Math.abs(n) * Math.pow(10, digits);
    var f = Math.floor(x);
    var diff = x - f;
    var res;
    if (diff > 0.5 + 1e-12) res = f + 1;
    else if (diff < 0.5 - 1e-12) res = f;
    else res = (f % 2 === 0) ? f : f + 1;
    var out = res / Math.pow(10, digits);
    return neg ? -out : out;
  }

  function emptyBucket() {
    var b = {};
    BUCKET_US.forEach(function (k) { b[k] = 0; });
    BUCKET_N.forEach(function (k) { b[k] = 0; });
    return b;
  }

  function Task(pid, comm) {
    this.pid = pid;
    this.comm = comm || ("pid-" + pid);
    this.running_us = 0;
    this.sleeping_us = 0;
    this.runnable_us = 0;
    this.preempt_us = 0;
    this.preempt_count = 0;
    this.resource_us = 0;
    this.resource_count = 0;
    this.irq_us = 0;
    this.irq_count = 0;
    this.switches = 0;
    this.migrations = 0;
    this.cpus = {};
    this.per_cpu = {};
    this.cpuOrder = [];
    this.preempt_by = {};
    this.irq_by = {};
    this.run_since = null;
    this.run_cpu = null;
    this.wait_since = null;
    this.wait_kind = null;
    this.wait_cpu = null;
    this.waiter = null;
    this.last_cpu = null;
  }

  Task.prototype.cpuBucket = function (cpu) {
    if (cpu == null) return null;
    var b = this.per_cpu[cpu];
    if (!b) {
      b = emptyBucket();
      this.per_cpu[cpu] = b;
      this.cpuOrder.push(cpu);
    }
    return b;
  };

  Task.prototype.addUs = function (field, amount, cpu) {
    this[field] += amount;
    var b = this.cpuBucket(cpu);
    if (b) b[field] += amount;
  };

  Task.prototype.addN = function (field, n, cpu) {
    this[field] += n;
    var b = this.cpuBucket(cpu);
    if (b) b[field] += n;
  };

  Task.prototype.noteCpu = function (cpu) {
    this.cpus[cpu] = true;
    if (this.last_cpu != null && this.last_cpu !== cpu) this.addN("migrations", 1, cpu);
    this.last_cpu = cpu;
  };

  Task.prototype.closeRun = function () {
    this.run_since = null;
    this.run_cpu = null;
  };

  Task.prototype.startRun = function (ts, cpu) {
    this.closeRun();
    this.run_since = ts;
    this.run_cpu = cpu;
    if (cpu != null) {
      this.cpus[cpu] = true;
      this.last_cpu = cpu;
    }
  };

  Task.prototype.closeWait = function (ts) {
    if (this.wait_since == null || this.wait_kind == null) return;
    var dur = ts > this.wait_since ? ts - this.wait_since : 0;
    var kind = this.wait_kind;
    var cpu = this.wait_cpu;
    if (kind === "preempt") {
      this.addUs("preempt_us", dur, cpu);
      if (this.waiter) {
        var key = this.waiter[0] + "\0" + this.waiter[1];
        var rec = this.preempt_by[key];
        if (!rec) rec = this.preempt_by[key] = [this.waiter[0], this.waiter[1], 0, 0];
        rec[2] += dur;
        rec[3] += 1;
      }
    } else if (kind === "resource") {
      this.addUs("resource_us", dur, cpu);
    } else if (kind === "sleep") {
      this.addUs("sleeping_us", dur, cpu);
    } else if (kind === "runnable") {
      this.addUs("runnable_us", dur, cpu);
    }
    this.wait_since = null;
    this.wait_kind = null;
    this.wait_cpu = null;
    this.waiter = null;
  };

  Task.prototype.startWait = function (ts, kind, waiter, cpu) {
    this.closeWait(ts);
    this.wait_since = ts;
    this.wait_kind = kind;
    this.waiter = waiter || null;
    this.wait_cpu = cpu != null ? cpu : this.last_cpu;
  };

  function Engine(collectTimeline) {
    this.tasks = new Map();
    this.cpu_pid = {};
    this.cpu_irq = {};
    this.cpu_last_ts = {};
    this.start_ts = null;
    this.end_ts = null;
    this.event_count = 0;
    this.parsed_count = 0;
    this.warnings = [];
    this.format = "unknown";
    this.cpus_seen = {};
    this.timeline = collectTimeline ? { intervals: [], lastByCpu: new Map(), truncated: false } : null;
  }

  Engine.prototype.task = function (pid, comm) {
    var t = this.tasks.get(pid);
    if (!t) {
      t = new Task(pid, comm || ("pid-" + pid));
      this.tasks.set(pid, t);
    } else if (comm && comm !== t.comm && !isIdle(comm, pid)) {
      t.comm = comm;
    }
    return t;
  };

  Engine.prototype.stamp = function (ts) {
    if (this.start_ts == null || ts < this.start_ts) this.start_ts = ts;
    if (this.end_ts == null || ts > this.end_ts) this.end_ts = ts;
  };

  Engine.prototype.recordInterval = function (cpu, start, end, pid, irq) {
    var timeline = this.timeline;
    if (!timeline || cpu == null || pid == null || end <= start) return;
    var previous = timeline.lastByCpu.get(cpu);
    if (previous && previous[2] === start && previous[3] === pid && previous[4] === irq) {
      previous[2] = end;
      return;
    }
    if (timeline.intervals.length >= 50000) {
      timeline.lastByCpu.delete(cpu);
      timeline.truncated = true;
      return;
    }
    var interval = [cpu, start, end, pid, irq];
    timeline.lastByCpu.set(cpu, interval);
    timeline.intervals.push(interval);
  };

  /* Same-CPU dt goes to the IRQ stack top, otherwise to the current task's
   * running time — matching Fantasy-Land first_test/trace_analyzer.py. */
  Engine.prototype.advance = function (cpu, ts) {
    var last = this.cpu_last_ts[cpu];
    this.cpu_last_ts[cpu] = ts;
    if (last == null || ts < last) return;
    var dt = ts - last;
    if (dt <= 0) return;
    var stack = this.cpu_irq[cpu];
    var pid = this.cpu_pid[cpu];
    if (stack && stack.length) {
      var irq = stack[stack.length - 1];
      this.recordInterval(cpu, last, ts, pid, irq.name);
      irq.acc += dt;
      return;
    }
    this.recordInterval(cpu, last, ts, pid, null);
    if (pid == null || isIdle(null, pid)) return;
    this.task(pid).addUs("running_us", dt, cpu);
  };

  Engine.prototype.irqOpen = function (cpu, ts, name) {
    this.advance(cpu, ts);
    if (!this.cpu_irq[cpu]) this.cpu_irq[cpu] = [];
    var pid = this.cpu_pid[cpu];
    this.cpu_irq[cpu].push({ name: name || "irq", pid: pid, acc: 0 });
  };

  Engine.prototype.irqClose = function (cpu, ts) {
    this.advance(cpu, ts);
    var stack = this.cpu_irq[cpu];
    if (!stack || !stack.length) return;
    var rec = stack.pop();
    var pid = rec.pid;
    var name = rec.name || "irq";
    var dur = rec.acc;
    if (pid == null || isIdle(null, pid)) return;
    var t = this.task(pid);
    t.addN("irq_count", 1, cpu);
    var hit = t.irq_by[name];
    if (!hit) hit = t.irq_by[name] = [name, 0, 0];
    hit[2] += 1;
    if (dur <= 0) return;
    t.addUs("irq_us", dur, cpu);
    hit[1] += dur;
  };

  Engine.prototype.schedSwitch = function (ts, cpu, prevPid, prevComm, prevState, nextPid, nextComm) {
    this.advance(cpu, ts);
    this.cpus_seen[cpu] = true;
    var cur = this.cpu_pid[cpu];
    if (cur != null && cur !== prevPid) this.task(cur).closeRun();
    var prev = this.task(prevPid, prevComm);
    prev.noteCpu(cpu);
    prev.closeRun();
    if (!isIdle(prevComm, prevPid)) {
      prev.addN("switches", 1, cpu);
      var st = parseState(prevState);
      var waiter = isIdle(nextComm, nextPid) ? null : [nextComm, nextPid];
      if (st === "R") {
        prev.addN("preempt_count", 1, cpu);
        prev.startWait(ts, "preempt", waiter, cpu);
      } else if (st === "D") {
        prev.addN("resource_count", 1, cpu);
        prev.startWait(ts, "resource", null, cpu);
      } else {
        prev.startWait(ts, "sleep", null, cpu);
      }
    }
    var nxt = this.task(nextPid, nextComm);
    nxt.noteCpu(cpu);
    nxt.closeWait(ts);
    nxt.startRun(ts, cpu);
    this.cpu_pid[cpu] = nextPid;
  };

  Engine.prototype.wakeup = function (ts, pid, comm) {
    var t = this.task(pid, comm);
    if (t.run_since != null) return;
    if (t.wait_kind === "sleep" || t.wait_kind === "resource" || t.wait_kind === "preempt") {
      t.closeWait(ts);
      t.startWait(ts, "runnable");
    } else if (t.wait_kind == null) {
      t.startWait(ts, "runnable");
    }
  };

  Engine.prototype.migrate = function (ts, pid, comm, orig, dest) {
    var t = this.task(pid, comm);
    t.addN("migrations", 1, dest != null ? dest : orig);
    if (orig != null) t.cpus[orig] = true;
    if (dest != null) {
      t.cpus[dest] = true;
      t.last_cpu = dest;
    }
  };

  Engine.prototype.flush = function () {};

  function parseSwitchArgs(args) {
    var parts = String(args || "").split(/\s*==>\s*/);
    var left = kv(parts[0] || args);
    var right = kv(parts.length > 1 ? parts[1] : "");
    var prevPid = left.prev_pid;
    var nextPid = right.next_pid || left.next_pid;
    if (prevPid == null || nextPid == null) return null;
    return {
      prev_pid: prevPid,
      prev_comm: left.prev_comm || "",
      prev_state: left.prev_state || "S",
      next_pid: nextPid,
      next_comm: right.next_comm || left.next_comm || ""
    };
  }

  function feedEvent(eng, ev, ts, cpu, comm, pid, args) {
    eng.stamp(ts);
    eng.parsed_count += 1;
    var name = normEvent(ev);
    if (name === "sched_switch" || name === "sched_switch_prev") {
      var parsed = parseSwitchArgs(args);
      if (!parsed) return;
      eng.schedSwitch(ts, cpu, intv(parsed.prev_pid), parsed.prev_comm || comm, parsed.prev_state, intv(parsed.next_pid), parsed.next_comm);
      return;
    }
    if (name === "sched_wakeup" || name === "sched_waking" || name === "sched_wakeup_new") {
      var wk = kv(args);
      eng.wakeup(ts, intv(wk.pid != null ? wk.pid : pid), wk.comm || comm);
      return;
    }
    if (name === "sched_migrate_task") {
      var mg = kv(args);
      eng.migrate(
        ts,
        intv(mg.pid != null ? mg.pid : pid),
        mg.comm || comm,
        mg.orig_cpu != null ? intv(mg.orig_cpu) : null,
        mg.dest_cpu != null ? intv(mg.dest_cpu) : null
      );
      return;
    }
    if (name === "irq_handler_entry" || name === "softirq_entry" || name === "nmi_handler_entry") {
      var iq = kv(args);
      eng.irqOpen(cpu, ts, irqName(args, iq, name));
      return;
    }
    if (name === "irq_handler_exit" || name === "softirq_exit" || name === "nmi_handler_exit") {
      eng.irqClose(cpu, ts);
      return;
    }
    eng.advance(cpu, ts);
  }

  function feedLine(eng, raw) {
    var line = String(raw).replace(/[\r\n]+$/g, "");
    if (!line || line.charAt(0) === "#" || line.charAt(0) === "=") return null;
    eng.event_count += 1;
    var m = FTRACE_RE.exec(line);
    var kind = "ftrace";
    if (!m) {
      m = PERF_RE.exec(line);
      kind = "perf";
    }
    if (!m) return null;
    var ts = parseFloat(m.groups.ts) * US;
    var cpu = parseInt(m.groups.cpu, 10);
    var pid = parseInt(m.groups.pid, 10);
    var comm = String(m.groups.comm || "").trim();
    feedEvent(eng, m.groups.event, ts, cpu, comm, pid, m.groups.args || "");
    return kind;
  }

  function parseText(text, eng) {
    var ftraceHits = 0;
    var perfHits = 0;
    var lines = typeof text === "string" ? splitLines(text) : text;
    for (var i = 0; i < lines.length; i++) {
      if (i >= MAX_EVENTS) {
        eng.warnings.push("事件超过 " + MAX_EVENTS + " 行，后续已截断");
        break;
      }
      var kind = feedLine(eng, lines[i]);
      if (kind === "ftrace") ftraceHits += 1;
      else if (kind === "perf") perfHits += 1;
    }
    if (ftraceHits === 0 && perfHits === 0) throw new Error("无法识别为 Linux ftrace 或 perf script 文本");
    eng.format = ftraceHits >= perfHits ? "ftrace" : "perf-script";
  }

  function jsonTsToUs(ts) {
    var v = Number(ts);
    if (!isFinite(v)) return null;
    if (v > 1e15) return v / 1000;
    if (v > 1e12) return v > 1e14 ? v / 1000 : v;
    return v;
  }

  function iterJsonEvents(obj, fn) {
    if (Array.isArray(obj)) {
      obj.forEach(function (item) { if (item && typeof item === "object") fn(item); });
      return;
    }
    if (!obj || typeof obj !== "object") return;
    ["traceEvents", "events", "ftraceEvents"].forEach(function (key) {
      var arr = obj[key];
      if (Array.isArray(arr)) arr.forEach(function (item) { if (item && typeof item === "object") fn(item); });
    });
    if (typeof obj.systemTraceEvents === "string" && obj.systemTraceEvents.trim()) {
      fn({ _embedded_text: obj.systemTraceEvents });
    }
  }

  function Preparsed(payload) {
    this.preparsed = true;
    this.payload = payload;
    this.message = "preparsed";
  }

  function parseJson(text, eng) {
    var obj;
    try { obj = JSON.parse(text); }
    catch (exc) { throw new Error("JSON 无法解析：" + ((exc && exc.message) || exc)); }
    if (obj && typeof obj === "object" && !Array.isArray(obj) && obj.ok && Array.isArray(obj.threads)) {
      eng.format = "preparsed";
      throw new Preparsed(obj);
    }
    var n = 0;
    var sawSched = false;
    var slices = [];
    iterJsonEvents(obj, function (ev) {
      if (n > MAX_EVENTS) return;
      var embedded = ev._embedded_text;
      if (typeof embedded === "string") {
        parseText(embedded, eng);
        return;
      }
      var name = String(ev.name || ev.cat || "");
      var args = ev.args && typeof ev.args === "object" ? ev.args : {};
      var ts = jsonTsToUs(Object.prototype.hasOwnProperty.call(ev, "ts") ? ev.ts : ev.timestamp);
      if (ts == null) return;
      var cpu = intv(ev.cpu != null ? ev.cpu : args.cpu);
      var pid = intv(ev.tid != null ? ev.tid : (ev.pid != null ? ev.pid : args.pid));
      var comm = String(args.comm || ev.name || ("pid-" + pid));
      n += 1;
      if (n > MAX_EVENTS) {
        eng.warnings.push("JSON 事件超过 " + MAX_EVENTS + "，后续已截断");
        return;
      }
      var norm = normEvent(name);
      if (norm.indexOf("sched_switch") >= 0) {
        sawSched = true;
        var prevState = String(args.prev_state != null ? args.prev_state : (args.state != null ? args.state : "S"));
        var dummy = "prev_comm=" + (args.prev_comm != null ? args.prev_comm : comm) +
          " prev_pid=" + (args.prev_pid != null ? args.prev_pid : pid) +
          " prev_state=" + prevState +
          " ==> next_comm=" + (args.next_comm != null ? args.next_comm : "") +
          " next_pid=" + (args.next_pid != null ? args.next_pid : 0);
        feedEvent(eng, "sched_switch", ts, cpu, comm, pid, dummy);
        return;
      }
      if (norm.indexOf("sched_wakeup") >= 0 || norm.indexOf("sched_waking") >= 0) {
        sawSched = true;
        feedEvent(eng, "sched_wakeup", ts, cpu, comm, pid, "comm=" + (args.comm != null ? args.comm : comm) + " pid=" + (args.pid != null ? args.pid : pid));
        return;
      }
      if (norm.indexOf("sched_migrate") >= 0) {
        sawSched = true;
        var orig = args.orig_cpu != null ? args.orig_cpu : (args.src_cpu != null ? args.src_cpu : 0);
        var dest = args.dest_cpu != null ? args.dest_cpu : (args.dst_cpu != null ? args.dst_cpu : cpu);
        feedEvent(eng, "sched_migrate_task", ts, cpu, comm, pid,
          "comm=" + (args.comm != null ? args.comm : comm) + " pid=" + (args.pid != null ? args.pid : pid) +
          " orig_cpu=" + orig + " dest_cpu=" + dest);
        return;
      }
      if (norm.indexOf("irq_handler_entry") >= 0 || norm.indexOf("softirq_entry") >= 0) {
        feedEvent(eng, "irq_handler_entry", ts, cpu, comm, pid,
          "irq=" + (args.irq != null ? args.irq : 0) + " name=" + (args.name != null ? args.name : (args.action != null ? args.action : norm)));
        return;
      }
      if (norm.indexOf("irq_handler_exit") >= 0 || norm.indexOf("softirq_exit") >= 0) {
        feedEvent(eng, "irq_handler_exit", ts, cpu, comm, pid, "");
        return;
      }
      var ph = String(ev.ph || "");
      var dur = ev.dur;
      var cat = String(ev.cat || "");
      if ((ph === "X" || ph === "B") && dur != null && dur !== "" &&
          (cat.toLowerCase().indexOf("cpu") >= 0 || cat.toLowerCase().indexOf("sched") >= 0 || cat.toLowerCase().indexOf("thread") >= 0)) {
        slices.push([ts, jsonTsToUs(dur) || 0, cpu, pid, comm]);
      }
    });
    if (sawSched) {
      eng.format = "chrome-json";
      return;
    }
    if (slices.length) {
      eng.format = "chrome-slices";
      eng.warnings.push("JSON 中没有 sched_switch，已按 CPU 切片估算运行时长；打断/睡眠口径不完整");
      slices.forEach(function (s) {
        var t = eng.task(s[3], s[4]);
        t.noteCpu(s[2]);
        t.addUs("running_us", s[1], s[2]);
        eng.recordInterval(s[2], s[0], s[0] + s[1], s[3], null);
        eng.stamp(s[0]);
        eng.stamp(s[0] + s[1]);
        eng.parsed_count += 1;
      });
      return;
    }
    if (eng.parsed_count === 0) throw new Error("JSON 中没有可识别的调度事件（需要 sched_switch 或 CPU 切片）");
    eng.format = "chrome-json";
  }

  function pct(part, whole) {
    if (whole <= 0) return 0;
    return pyRound(100 * part / whole, 2);
  }

  function metricsDict(running, sleeping, runnable, preemptUs, preemptCount, resourceUs, resourceCount, irqUs, irqCount, switches, migrations) {
    return {
      runningUs: pyRound(running, 3),
      sleepingUs: pyRound(sleeping, 3),
      runnableUs: pyRound(runnable, 3),
      preemptUs: pyRound(preemptUs, 3),
      preemptCount: preemptCount | 0,
      preemptPct: pct(preemptUs, running),
      resourceUs: pyRound(resourceUs, 3),
      resourceCount: resourceCount | 0,
      resourcePct: pct(resourceUs, running),
      irqUs: pyRound(irqUs, 3),
      irqCount: irqCount | 0,
      irqPct: pct(irqUs, running),
      switches: switches | 0,
      migrations: migrations | 0
    };
  }

  function sortedNums(obj) {
    return Object.keys(obj).map(function (k) { return +k; }).filter(function (n) { return !isNaN(n); }).sort(function (a, b) { return a - b; });
  }

  function taskRow(t) {
    var items = Object.keys(t.preempt_by).map(function (k) { return t.preempt_by[k]; });
    items.sort(function (a, b) { return b[2] - a[2]; });
    var preemptBy = [];
    items.slice(0, 8).forEach(function (rec) {
      if (isIdle(rec[0], rec[1])) return;
      preemptBy.push({ comm: rec[0], pid: rec[1], us: pyRound(rec[2], 3), count: rec[3] | 0 });
    });
    var irqItems = Object.keys(t.irq_by).map(function (k) { return t.irq_by[k]; });
    irqItems.sort(function (a, b) { return b[1] - a[1]; });
    var irqBy = irqItems.slice(0, 8).map(function (rec) {
      return { name: rec[0], us: pyRound(rec[1], 3), count: rec[2] | 0 };
    });
    var byCpu = {};
    t.cpuOrder.forEach(function (cpu) {
      var b = t.per_cpu[cpu];
      if (!b) return;
      byCpu[String(cpu | 0)] = metricsDict(
        b.running_us, b.sleeping_us, b.runnable_us, b.preempt_us, b.preempt_count,
        b.resource_us, b.resource_count, b.irq_us, b.irq_count, b.switches, b.migrations
      );
    });
    var row = {
      pid: t.pid,
      tid: t.pid,
      comm: t.comm,
      cpus: sortedNums(t.cpus),
      preemptBy: preemptBy,
      irqBy: irqBy,
      byCpu: byCpu
    };
    var m = metricsDict(
      t.running_us, t.sleeping_us, t.runnable_us, t.preempt_us, t.preempt_count,
      t.resource_us, t.resource_count, t.irq_us, t.irq_count, t.switches, t.migrations
    );
    Object.keys(m).forEach(function (k) { row[k] = m[k]; });
    return row;
  }

  function sumRows(rows, comm) {
    var keys = ["runningUs", "sleepingUs", "runnableUs", "preemptUs", "resourceUs", "irqUs", "preemptCount", "resourceCount", "irqCount", "switches", "migrations"];
    var acc = {};
    keys.forEach(function (k) { acc[k] = 0; });
    rows.forEach(function (r) {
      keys.forEach(function (k) { acc[k] += Number(r[k] || 0); });
    });
    var run = acc.runningUs;
    var pids = rows.slice().sort(function (a, b) { return (b.runningUs || 0) - (a.runningUs || 0); });
    return {
      comm: comm,
      runningUs: pyRound(acc.runningUs, 3),
      sleepingUs: pyRound(acc.sleepingUs, 3),
      runnableUs: pyRound(acc.runnableUs, 3),
      preemptUs: pyRound(acc.preemptUs, 3),
      preemptCount: acc.preemptCount | 0,
      preemptPct: pct(acc.preemptUs, run),
      resourceUs: pyRound(acc.resourceUs, 3),
      resourceCount: acc.resourceCount | 0,
      resourcePct: pct(acc.resourceUs, run),
      irqUs: pyRound(acc.irqUs, 3),
      irqCount: acc.irqCount | 0,
      irqPct: pct(acc.irqUs, run),
      switches: acc.switches | 0,
      migrations: acc.migrations | 0,
      pidCount: rows.length,
      pids: pids
    };
  }

  function buildResult(eng, filename, topN) {
    eng.flush();
    var groups = new Map();
    eng.tasks.forEach(function (t) {
      if (isIdle(t.comm, t.pid)) return;
      if (t.running_us <= 0 && t.preempt_count <= 0 && t.switches <= 0) return;
      if (!groups.has(t.comm)) groups.set(t.comm, []);
      groups.get(t.comm).push(taskRow(t));
    });
    var threads = [];
    groups.forEach(function (rows, comm) { threads.push(sumRows(rows, comm)); });
    threads.sort(function (a, b) { return b.runningUs - a.runningUs; });
    threads.forEach(function (th, i) { th.rank = i + 1; });
    var nTop = Math.max(1, topN || 10);
    var top = threads.slice(0, nTop);
    var labels = top.map(function (th) { return th.comm; });
    var cpus = sortedNums(eng.cpus_seen);
    if (!cpus.length) {
      var seen = {};
      eng.tasks.forEach(function (t) {
        Object.keys(t.cpus).forEach(function (c) { seen[c] = true; });
      });
      cpus = sortedNums(seen);
    }
    var taskCount = 0;
    threads.forEach(function (th) { taskCount += th.pids.length; });
    var timeline = eng.timeline;
    return {
      ok: true,
      format: eng.format,
      file: filename,
      summary: {
        durationUs: pyRound((eng.end_ts || 0) - (eng.start_ts || 0), 3),
        startTs: eng.start_ts,
        endTs: eng.end_ts,
        cpuCount: cpus.length,
        cpus: cpus,
        eventCount: eng.event_count || eng.parsed_count,
        parsedEvents: eng.parsed_count,
        threadCount: threads.length,
        taskCount: taskCount,
        warnings: eng.warnings
      },
      threads: threads,
      topN: nTop,
      ...(timeline && timeline.intervals.length ? { timeline: {
        intervals: timeline.intervals.map(function (span) {
          return [span[0], pyRound(span[1] - eng.start_ts, 3), pyRound(span[2] - eng.start_ts, 3), span[3], span[4]];
        }),
        truncated: timeline.truncated,
      } } : {}),
      charts: {
        overview: {
          labels: labels,
          running: top.map(function (th) { return th.runningUs; }),
          sleeping: top.map(function (th) { return th.sleepingUs; }),
          runnable: top.map(function (th) { return th.runnableUs; })
        },
        interrupt: {
          labels: labels,
          preempt: top.map(function (th) { return th.preemptUs; }),
          resource: top.map(function (th) { return th.resourceUs; }),
          irq: top.map(function (th) { return th.irqUs; })
        }
      }
    };
  }

  var NO_EVENTS = "没有解析到调度事件。请选择 ftrace / perf script / 含 sched_switch 的 Chrome tracing JSON。";

  function analyzeText(text, filename, topN, timeline) {
    var eng = new Engine(timeline);
    var body = String(text).replace(/^\uFEFF/, "");
    try {
      if (looksJson(body)) parseJson(body, eng);
      else parseText(body, eng);
    } catch (err) {
      if (err && err.preparsed) {
        var payload = {};
        Object.keys(err.payload || {}).forEach(function (k) { payload[k] = err.payload[k]; });
        payload.file = filename || "trace";
        payload.ok = true;
        return payload;
      }
      throw err;
    }
    if (eng.parsed_count === 0) throw new Error(NO_EVENTS);
    return buildResult(eng, filename || "trace", topN == null ? 10 : topN);
  }

  function u16(u8, o) { return u8[o] | (u8[o + 1] << 8); }
  function u32(u8, o) { return (u8[o] | (u8[o + 1] << 8) | (u8[o + 2] << 16) | (u8[o + 3] << 24)) >>> 0; }

  function zipEntries(u8) {
    var eocd = -1;
    var min = Math.max(0, u8.length - (22 + 65535));
    for (var i = u8.length - 22; i >= min; i--) {
      if (u8[i] === 0x50 && u8[i + 1] === 0x4b && u8[i + 2] === 0x05 && u8[i + 3] === 0x06) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error("不是有效的 zip / xlsx");
    var count = u16(u8, eocd + 10);
    var off = u32(u8, eocd + 16);
    var entries = [];
    var p = off;
    for (var n = 0; n < count; n++) {
      if (p + 46 > u8.length || u32(u8, p) !== 0x02014b50) break;
      var method = u16(u8, p + 10);
      var comp = u32(u8, p + 20);
      var nameLen = u16(u8, p + 28);
      var extraLen = u16(u8, p + 30);
      var commentLen = u16(u8, p + 32);
      var localOff = u32(u8, p + 42);
      var name = new TextDecoder("utf-8").decode(u8.subarray(p + 46, p + 46 + nameLen));
      entries.push({ name: name, method: method, compSize: comp, localOff: localOff });
      p += 46 + nameLen + extraLen + commentLen;
    }
    return entries;
  }

  function zipLocalData(u8, ent) {
    var p = ent.localOff;
    if (u32(u8, p) !== 0x04034b50) throw new Error("zip 本地头损坏");
    var nameLen = u16(u8, p + 26);
    var extraLen = u16(u8, p + 28);
    var start = p + 30 + nameLen + extraLen;
    return u8.subarray(start, start + ent.compSize);
  }

  function zipLooksXlsx(u8) {
    try {
      return zipEntries(u8).some(function (e) {
        return e.name === "[Content_Types].xml" || e.name.indexOf("xl/") === 0;
      });
    } catch (e) { return false; }
  }

  async function inflateRaw(u8) {
    var copy = u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
    if (typeof DecompressionStream !== "undefined") {
      try {
        var ds = new DecompressionStream("deflate-raw");
        var buf = await new Response(new Blob([copy]).stream().pipeThrough(ds)).arrayBuffer();
        return new Uint8Array(buf);
      } catch (err) {
        if (typeof require !== "function") throw new Error("当前浏览器无法解压 zip");
      }
    }
    if (typeof require === "function") {
      var zlib = require("zlib");
      return new Uint8Array(zlib.inflateRawSync(Buffer.from(copy)));
    }
    throw new Error("当前浏览器无法解压 zip");
  }

  async function gunzip(u8) {
    if (typeof DecompressionStream === "undefined") throw new Error("当前浏览器无法解压 gzip");
    var copy = u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
    var ds = new DecompressionStream("gzip");
    var buf = await new Response(new Blob([copy]).stream().pipeThrough(ds)).arrayBuffer();
    return new Uint8Array(buf);
  }

  async function zipRead(u8, ent) {
    var data = zipLocalData(u8, ent);
    if (ent.method === 0) return data.slice();
    if (ent.method === 8) return inflateRaw(data);
    throw new Error("不支持的 zip 压缩方式");
  }

  function toText(u8) {
    try { return new TextDecoder("utf-8", { fatal: true }).decode(u8); }
    catch (e) { return new TextDecoder("latin-1").decode(u8); }
  }

  var EXCEL_MSG = "这是 Excel 表，不是 CPU trace。请选择无扩展名的 cpu_trace_all，或 ftrace / perf script / JSON。";

  async function unzipFirstTrace(u8) {
    var ents = zipEntries(u8).filter(function (e) {
      return e.name && e.name.slice(-1) !== "/" && e.name.indexOf("__MACOSX") !== 0;
    });
    var preferred = ents.filter(function (e) {
      return /\.(txt|log|json|ftrace|trace)$/i.test(e.name);
    });
    var pick = (preferred.length ? preferred : ents)[0];
    if (!pick) throw new Error("zip 内没有可用的 trace 文件");
    return zipRead(u8, pick);
  }

  async function analyzeBytes(u8, filename, topN, timeline) {
    var raw = u8;
    if (raw.length >= 2 && raw[0] === 0x1f && raw[1] === 0x8b) raw = await gunzip(raw);
    else if (raw.length >= 4 && raw[0] === 0x50 && raw[1] === 0x4b) {
      if (zipLooksXlsx(raw)) throw new Error(EXCEL_MSG);
      raw = await unzipFirstTrace(raw);
    }
    return analyzeText(toText(raw), filename || "trace", topN == null ? 10 : topN, timeline);
  }

  function normHeader(name) {
    return String(name || "").trim().toLowerCase().replace(/ /g, "").replace(/-/g, "_");
  }

  function mapHeaders(headers) {
    var found = {};
    var norms = headers.map(normHeader);
    Object.keys(ALIASES).forEach(function (key) {
      var aliases = ALIASES[key];
      for (var i = 0; i < norms.length; i++) {
        if (aliases.indexOf(norms[i]) >= 0) { found[key] = i; break; }
      }
    });
    return found;
  }

  function num(val, def) {
    if (val == null || val === "") return def == null ? 0 : def;
    var n = Number(val);
    return isFinite(n) ? n : (def == null ? 0 : def);
  }

  function parseIrqBy(text) {
    var out = [];
    String(text || "").split("|").forEach(function (part) {
      var s = part.trim();
      if (!s || s.indexOf(":") < 0 || s.indexOf("x") < 0) return;
      var cut = s.lastIndexOf(":");
      var name = s.slice(0, cut).trim() || "irq";
      var rest = s.slice(cut + 1);
      var xi = rest.lastIndexOf("x");
      if (xi < 0) return;
      var us = Number(rest.slice(0, xi));
      var cnt = Number(rest.slice(xi + 1));
      if (!isFinite(us) || !isFinite(cnt)) return;
      out.push({ name: name, us: us, count: cnt | 0 });
    });
    return out;
  }

  function parsePreemptBy(text) {
    var out = [];
    String(text || "").split("|").forEach(function (part) {
      var s = part.trim();
      var at = s.indexOf("@");
      if (at < 0) return;
      var comm = s.slice(0, at).trim() || "?";
      var rest = s.slice(at + 1);
      var cut = rest.indexOf(":");
      if (cut < 0) return;
      var pid = Number(rest.slice(0, cut));
      var tail = rest.slice(cut + 1);
      var xi = tail.lastIndexOf("x");
      if (xi < 0) return;
      var us = Number(tail.slice(0, xi));
      var cnt = Number(tail.slice(xi + 1));
      if (!isFinite(pid) || !isFinite(us) || !isFinite(cnt)) return;
      out.push({ comm: comm, pid: pid | 0, us: us, count: cnt | 0 });
    });
    return out;
  }

  function isIrqMatrix(matrix) {
    if (!matrix || !matrix.length) return false;
    var found = mapHeaders(matrix[0].map(function (h) { return String(h || ""); }));
    return found.irqName != null && found.runningUs == null;
  }

  function rowsFromHeaderMatrix(matrix) {
    if (!matrix || !matrix.length) throw new Error("表格没有内容");
    var headers = matrix[0].map(function (h) { return String(h || ""); });
    var found = mapHeaders(headers);
    if (found.comm == null || found.pid == null) {
      throw new Error("表格缺少 comm / pid 列。请使用 Host 分析导出的表，或至少包含 comm、pid、runningUs。");
    }
    var out = [];
    for (var r = 1; r < matrix.length; r++) {
      var raw = matrix[r];
      if (!raw || !raw.some(function (x) { return String(x).trim(); })) continue;
      var rec = {};
      Object.keys(found).forEach(function (key) {
        var idx = found[key];
        rec[key] = idx < raw.length ? raw[idx] : "";
      });
      out.push(rec);
    }
    return out;
  }

  function parseCsv(text) {
    var rows = [];
    var row = [];
    var cur = "";
    var q = false;
    var s = String(text).replace(/^\uFEFF/, "");
    for (var i = 0; i < s.length; i++) {
      var c = s.charAt(i);
      if (q) {
        if (c === '"') {
          if (s.charAt(i + 1) === '"') { cur += '"'; i += 1; }
          else q = false;
        } else cur += c;
      } else if (c === '"') q = true;
      else if (c === ",") { row.push(cur); cur = ""; }
      else if (c === "\n") { row.push(cur); rows.push(row); row = []; cur = ""; }
      else if (c !== "\r") cur += c;
    }
    if (cur.length || row.length) { row.push(cur); rows.push(row); }
    return rows;
  }

  function decodeTableText(u8) {
    if (u8.length >= 2 && u8[0] === 0xff && u8[1] === 0xfe) return new TextDecoder("utf-16le").decode(u8);
    if (u8.length >= 2 && u8[0] === 0xfe && u8[1] === 0xff) return new TextDecoder("utf-16be").decode(u8);
    return new TextDecoder("utf-8").decode(u8);
  }

  function xmlDecode(s) {
    return String(s || "")
      .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
      .replace(/&apos;/g, "'").replace(/&amp;/g, "&");
  }

  function parseSharedStrings(xml) {
    var out = [];
    var re = /<(?:[\w]+:)?si\b[^>]*>([\s\S]*?)<\/(?:[\w]+:)?si>/g;
    var m;
    while ((m = re.exec(xml))) {
      var texts = [];
      var tr = /<(?:[\w]+:)?t\b[^>]*>([\s\S]*?)<\/(?:[\w]+:)?t>/g;
      var t;
      while ((t = tr.exec(m[1]))) texts.push(xmlDecode(t[1]));
      out.push(texts.join(""));
    }
    return out;
  }

  function colIndex(ref) {
    var n = 0;
    for (var i = 0; i < ref.length; i++) {
      var ch = ref.charCodeAt(i);
      if (ch >= 65 && ch <= 90) n = n * 26 + (ch - 64);
      else if (ch >= 97 && ch <= 122) n = n * 26 + (ch - 96);
      else break;
    }
    return Math.max(n - 1, 0);
  }

  function parseSheet(xml, shared) {
    var matrix = [];
    var rowRe = /<(?:[\w]+:)?row\b[^>]*>([\s\S]*?)<\/(?:[\w]+:)?row>/g;
    var rm;
    while ((rm = rowRe.exec(xml))) {
      var cells = {};
      var cellRe = /<(?:[\w]+:)?c\b([^>]*)(?:\/>|>([\s\S]*?)<\/(?:[\w]+:)?c>)/g;
      var cm;
      var any = false;
      while ((cm = cellRe.exec(rm[1]))) {
        var attrs = cm[1] || "";
        var body = cm[2] || "";
        var refM = /\br="([^"]+)"/.exec(attrs);
        var kindM = /\bt="([^"]+)"/.exec(attrs);
        var idx = colIndex(refM ? refM[1] : "");
        var kind = kindM ? kindM[1] : "";
        var val = "";
        if (kind === "inlineStr") {
          var tm = /<(?:[\w]+:)?t\b[^>]*>([\s\S]*?)<\/(?:[\w]+:)?t>/.exec(body);
          val = tm ? xmlDecode(tm[1]) : "";
        } else {
          var vm = /<(?:[\w]+:)?v\b[^>]*>([\s\S]*?)<\/(?:[\w]+:)?v>/.exec(body);
          var raw = vm ? vm[1] : "";
          if (kind === "s" && /^\d+$/.test(raw)) val = shared[parseInt(raw, 10)] || "";
          else val = raw;
        }
        cells[idx] = val || "";
        any = true;
      }
      if (!any) continue;
      var width = 0;
      Object.keys(cells).forEach(function (k) { if (+k >= width) width = +k + 1; });
      var line = [];
      for (var i = 0; i < width; i++) line.push(cells[i] != null ? cells[i] : "");
      matrix.push(line);
    }
    return matrix;
  }

  function rowsToResult(rows, filename, fmt, irqRows) {
    if (!rows || !rows.length) throw new Error("表格是空的");
    var groups = new Map();
    var index = {};
    var cpusSeen = {};
    rows.forEach(function (r) {
      var comm = String(r.comm || "unknown");
      var pid = intv(num(r.pid));
      var key = comm + "\0" + pid;
      var rec = index[key];
      if (!rec) {
        rec = { pid: pid, tid: pid, comm: comm, cpus: [], byCpu: {}, irqBy: [], preemptBy: [] };
        METRIC_KEYS.forEach(function (k) { rec[k] = 0; });
        index[key] = rec;
        if (!groups.has(comm)) groups.set(comm, []);
        groups.get(comm).push(rec);
      }
      var metrics = {};
      METRIC_KEYS.forEach(function (k) { metrics[k] = num(r[k]); });
      metrics.preemptCount = metrics.preemptCount | 0;
      metrics.resourceCount = metrics.resourceCount | 0;
      metrics.irqCount = metrics.irqCount | 0;
      metrics.switches = metrics.switches | 0;
      metrics.migrations = metrics.migrations | 0;
      var cpu = r.cpu;
      if (cpu == null || cpu === "" || cpu === "all" || cpu === "ALL") {
        Object.keys(metrics).forEach(function (k) { rec[k] = metrics[k]; });
        if (!(irqRows && irqRows.length) && r.irqBy && !(rec.irqBy && rec.irqBy.length)) rec.irqBy = parseIrqBy(r.irqBy);
        if (r.preemptBy && !(rec.preemptBy && rec.preemptBy.length)) rec.preemptBy = parsePreemptBy(r.preemptBy);
      } else {
        var cpuI = parseInt(String(cpu), 10);
        if (isNaN(cpuI)) {
          Object.keys(metrics).forEach(function (k) { rec[k] = metrics[k]; });
          return;
        }
        rec.byCpu[String(cpuI)] = metrics;
        if (rec.cpus.indexOf(cpuI) < 0) rec.cpus.push(cpuI);
        cpusSeen[cpuI] = true;
      }
    });
    (irqRows || []).forEach(function (irq) {
      var comm = String(irq.comm || "unknown");
      var pid = intv(num(irq.pid));
      var rec = index[comm + "\0" + pid];
      if (!rec) return;
      rec.irqBy = rec.irqBy || [];
      rec.irqBy.push({
        name: String(irq.irqName || irq.name || "irq").trim() || "irq",
        us: num(irq.irqUs != null && irq.irqUs !== "" ? irq.irqUs : irq.us),
        count: intv(num(irq.irqCount != null && irq.irqCount !== "" ? irq.irqCount : irq.count))
      });
    });
    Object.keys(index).forEach(function (key) {
      var rec = index[key];
      var seen = {};
      (rec.irqBy || []).forEach(function (item) {
        var k = String(item.name || "irq");
        if (!seen[k]) seen[k] = { name: k, us: 0, count: 0 };
        seen[k].us += Number(item.us) || 0;
        seen[k].count += item.count | 0;
      });
      rec.irqBy = Object.keys(seen).map(function (k) { return seen[k]; })
        .sort(function (a, b) { return b.us - a.us; }).slice(0, 8);
    });
    var threads = [];
    groups.forEach(function (pids, comm) {
      pids.forEach(function (p) { p.cpus = (p.cpus || []).slice().sort(function (a, b) { return a - b; }); });
      var acc = {};
      METRIC_KEYS.forEach(function (k) { acc[k] = 0; });
      pids.forEach(function (p) {
        METRIC_KEYS.forEach(function (k) { acc[k] += Number(p[k] || 0); });
      });
      var run = acc.runningUs;
      function pp(part) { return run ? pyRound(100 * part / run, 2) : 0; }
      var sorted = pids.slice().sort(function (a, b) { return Number(b.runningUs || 0) - Number(a.runningUs || 0); });
      threads.push({
        comm: comm,
        runningUs: pyRound(acc.runningUs, 3),
        sleepingUs: pyRound(acc.sleepingUs, 3),
        runnableUs: pyRound(acc.runnableUs, 3),
        preemptUs: pyRound(acc.preemptUs, 3),
        preemptCount: acc.preemptCount | 0,
        preemptPct: pp(acc.preemptUs),
        resourceUs: pyRound(acc.resourceUs, 3),
        resourceCount: acc.resourceCount | 0,
        resourcePct: pp(acc.resourceUs),
        irqUs: pyRound(acc.irqUs, 3),
        irqCount: acc.irqCount | 0,
        irqPct: pp(acc.irqUs),
        switches: acc.switches | 0,
        migrations: acc.migrations | 0,
        pidCount: pids.length,
        pids: sorted
      });
    });
    threads.sort(function (a, b) { return b.runningUs - a.runningUs; });
    threads.forEach(function (th, i) { th.rank = i + 1; });
    var top = threads.slice(0, 10);
    var cpus = sortedNums(cpusSeen);
    var taskCount = 0;
    threads.forEach(function (th) { taskCount += th.pids.length; });
    return {
      ok: true,
      format: fmt || "table",
      file: filename,
      summary: {
        durationUs: 0,
        cpuCount: cpus.length,
        cpus: cpus,
        eventCount: 0,
        parsedEvents: 0,
        threadCount: threads.length,
        taskCount: taskCount,
        warnings: ["由表格导入，无原始 trace 事件"]
      },
      threads: threads,
      topN: 10,
      charts: {
        overview: {
          labels: top.map(function (t) { return t.comm; }),
          running: top.map(function (t) { return t.runningUs; }),
          sleeping: top.map(function (t) { return t.sleepingUs; }),
          runnable: top.map(function (t) { return t.runnableUs; })
        },
        interrupt: {
          labels: top.map(function (t) { return t.comm; }),
          preempt: top.map(function (t) { return t.preemptUs; }),
          resource: top.map(function (t) { return t.resourceUs; }),
          irq: top.map(function (t) { return t.irqUs; })
        }
      }
    };
  }

  async function readXlsxBook(u8) {
    var ents = zipEntries(u8);
    var byName = {};
    ents.forEach(function (e) { byName[e.name] = e; });
    var shared = [];
    if (byName["xl/sharedStrings.xml"]) {
      shared = parseSharedStrings(toText(await zipRead(u8, byName["xl/sharedStrings.xml"])));
    }
    var sheets = ents.filter(function (e) {
      return e.name.indexOf("xl/worksheets/sheet") === 0 && e.name.slice(-4) === ".xml";
    }).sort(function (a, b) { return a.name.localeCompare(b.name); });
    if (!sheets.length) throw new Error("xlsx 里没有工作表");
    var pidRows = [];
    var irqRows = [];
    for (var i = 0; i < sheets.length; i++) {
      var xml = toText(await zipRead(u8, sheets[i]));
      var matrix = parseSheet(xml, shared);
      if (!matrix.length) continue;
      var rows = rowsFromHeaderMatrix(matrix);
      if (isIrqMatrix(matrix)) irqRows = irqRows.concat(rows);
      else pidRows = pidRows.concat(rows);
    }
    if (!pidRows.length) throw new Error("表格缺少 comm / pid 列。请使用 Host 分析导出的表，或至少包含 comm、pid、runningUs。");
    return { pidRows: pidRows, irqRows: irqRows };
  }

  async function readXlsxRows(u8) {
    var book = await readXlsxBook(u8);
    return book.pidRows;
  }

  function readFileBuf(file) {
    if (file && typeof file.arrayBuffer === "function") return file.arrayBuffer();
    return new Promise(function (res, rej) {
      if (typeof FileReader === "undefined") { rej(new Error("无法读取本地文件")); return; }
      var rd = new FileReader();
      rd.onload = function () { res(rd.result); };
      rd.onerror = function () { rej(new Error("读取失败")); };
      rd.readAsArrayBuffer(file);
    });
  }

  async function consumeTextFile(file, eng) {
    if (!file.stream) {
      parseText(toText(new Uint8Array(await readFileBuf(file))), eng);
      return;
    }
    var reader = file.stream().getReader();
    var dec = new TextDecoder("utf-8");
    var buf = "";
    var i = 0;
    var ftraceHits = 0;
    var perfHits = 0;
    var truncated = false;
    function take(line) {
      if (i >= MAX_EVENTS) { truncated = true; return false; }
      var kind = feedLine(eng, line);
      if (kind === "ftrace") ftraceHits += 1;
      else if (kind === "perf") perfHits += 1;
      i += 1;
      return true;
    }
    try {
      while (!truncated) {
        var chunk = await reader.read();
        buf += dec.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
        var nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          var line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          if (!take(line)) break;
        }
        if (chunk.done) break;
      }
    } finally {
      try { reader.releaseLock(); } catch (e) {}
    }
    if (!truncated && buf) take(buf);
    if (truncated) eng.warnings.push("事件超过 " + MAX_EVENTS + " 行，后续已截断");
    if (ftraceHits === 0 && perfHits === 0) throw new Error("无法识别为 Linux ftrace 或 perf script 文本");
    eng.format = ftraceHits >= perfHits ? "ftrace" : "perf-script";
  }

  async function analyzeFile(file, opts) {
    if (!file) throw new Error("未选择文件");
    var name = file.name || "trace";
    var topN = opts && opts.topN != null ? opts.topN : 50;
    var timeline = opts && opts.timeline;
    var lower = String(name).toLowerCase();
    if (/\.(xls|xlsb)$/.test(lower)) throw new Error("请另存为 .xlsx 或 .csv 后再导入。");
    var packed = /\.(xlsx|xlsm|csv|gz|zip)$/.test(lower);
    var head = null;
    if (!packed && file.slice) {
      head = new Uint8Array(await file.slice(0, 4).arrayBuffer());
      if ((head[0] === 0x1f && head[1] === 0x8b) || (head[0] === 0x50 && head[1] === 0x4b)) packed = true;
    } else if (!packed) packed = true;
    if (packed) {
      var buf = new Uint8Array(await readFileBuf(file));
      if (/\.(xlsx|xlsm)$/.test(lower)) {
        var book = await readXlsxBook(buf);
        return rowsToResult(book.pidRows, name, "xlsx", book.irqRows);
      }
      if (/\.csv$/.test(lower)) return rowsToResult(rowsFromHeaderMatrix(parseCsv(decodeTableText(buf))), name, "csv");
      if (buf.length >= 4 && buf[0] === 0x50 && buf[1] === 0x4b && zipLooksXlsx(buf)) throw new Error(EXCEL_MSG);
      if (/\.gz$/i.test(lower) || (buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b) ||
          (buf.length >= 2 && buf[0] === 0x50 && buf[1] === 0x4b)) {
        return analyzeBytes(buf, name, topN, timeline);
      }
      return analyzeText(toText(buf), name, topN, timeline);
    }
    var sample = toText(new Uint8Array(await file.slice(0, 512).arrayBuffer()));
    if (looksJson(sample)) return analyzeText(toText(new Uint8Array(await readFileBuf(file))), name, topN, timeline);
    var eng = new Engine(timeline);
    await consumeTextFile(file, eng);
    if (eng.parsed_count === 0) throw new Error(NO_EVENTS);
    return buildResult(eng, name, topN);
  }

  return {
    analyzeText: analyzeText,
    analyzeBytes: analyzeBytes,
    analyzeFile: analyzeFile,
    rowsToResult: rowsToResult
  };
});
