/* CPU 运行区间以 trace 起点为零点，空白区表示没有可用的调度事件。 */
(function (global) {
  "use strict";
  const el = id => document.getElementById(id);
  const laneHeight = 25;
  const axisHeight = 26;
  const labelWidth = 64;
  const lanesPerPage = 16;
  const lanes = new Map();
  const names = new Map();
  let result, canvas, activePids, cpuFilter;
  let duration = 0, zoom = 1, position = 0, cpuPage = 0;
  let plottedCpus = [];

  function rebuild(source) {
    lanes.clear();
    names.clear();
    duration = Number(source.summary?.durationUs) || 0;
    zoom = 1;
    position = 0;
    cpuPage = 0;
    for (const thread of source.threads) {
      for (const pid of thread.pids || []) names.set(pid.pid, thread.comm);
    }
    const intervals = source.timeline?.intervals;
    if (!Array.isArray(intervals)) return;
    for (const span of intervals) {
      if (!Array.isArray(span) || !Number.isFinite(span[0]) || !Number.isFinite(span[1]) ||
          !Number.isFinite(span[2]) || span[2] <= span[1]) continue;
      if (!lanes.has(span[0])) lanes.set(span[0], []);
      lanes.get(span[0]).push(span);
      duration = Math.max(duration, span[2]);
    }
  }

  function getWindow() {
    const span = duration / zoom;
    const start = (duration - span) * position;
    return { start, end: start + span, span };
  }

  function drawLane(context, cpu, index, width, range) {
    const y = axisHeight + index * laneHeight;
    context.fillStyle = index % 2 ? "#edf2f7" : "#f5f8fb";
    context.fillRect(labelWidth, y, width, laneHeight - 1);
    context.fillStyle = "#334155";
    context.fillText(`CPU ${cpu}`, 7, y + 16);
    for (const [, start, end, pid, irq] of lanes.get(cpu)) {
      if (end <= range.start || start >= range.end) continue;
      const left = (Math.max(start, range.start) - range.start) * width / range.span;
      const right = (Math.min(end, range.end) - range.start) * width / range.span;
      context.fillStyle = irq ? "#b45309" : pid === 0 ? "#cbd5e1" : activePids.has(pid) ? "#2563eb" : "#64748b";
      context.fillRect(labelWidth + left, y + 4, Math.min(width - left, Math.max(1, right - left)), laneHeight - 9);
    }
  }

  function render() {
    if (!result || !canvas) return;
    const cpus = Array.from(lanes.keys()).filter(cpu => cpuFilter === "all" || String(cpu) === cpuFilter).sort((a, b) => a - b);
    const pages = Math.max(1, Math.ceil(cpus.length / lanesPerPage));
    cpuPage = Math.max(0, Math.min(pages - 1, cpuPage));
    plottedCpus = cpus.slice(cpuPage * lanesPerPage, (cpuPage + 1) * lanesPerPage);
    const visible = plottedCpus.length > 0;
    canvas.hidden = !visible;
    el("timelineTools").hidden = !visible;
    el("timelineScroll").hidden = !visible || zoom === 1;
    el("timelineDetail").textContent = "";
    if (!visible) {
      el("timelineMeta").textContent = lanes.size
        ? "所选 CPU 没有可绘制的调度区间。"
        : "此文件没有带时序的 CPU 调度区间。线程和 PID 统计仍可查看。";
      return;
    }
    const range = getWindow();
    const part = pages > 1 ? `第 ${cpuPage + 1} / ${pages} 组 CPU · ` : "";
    const truncation = result.timeline.truncated ? " · 记录上限 50,000 个区间，后续仅纳入统计" : "";
    el("timelineMeta").textContent = part + "蓝色：选中线程 · 灰色：其他线程或空闲 · 橙色：中断" + truncation;
    el("timelinePrevCpu").hidden = pages === 1;
    el("timelinePrevCpu").disabled = cpuPage === 0;
    el("timelineNextCpu").hidden = pages === 1;
    el("timelineNextCpu").disabled = cpuPage + 1 >= pages;
    el("timelineZoomIn").disabled = zoom >= 1024;
    el("timelineZoomOut").disabled = zoom === 1;
    el("timelinePosition").value = Math.round(position * 1000);

    const width = canvas.clientWidth;
    if (width <= labelWidth) return;
    const height = axisHeight + plottedCpus.length * laneHeight;
    const scale = Math.min(2, global.devicePixelRatio || 1);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.style.height = `${height}px`;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(scale, scale);
    context.font = "12px system-ui, sans-serif";
    const plotWidth = width - labelWidth;
    for (const [index, cpu] of plottedCpus.entries()) drawLane(context, cpu, index, plotWidth, range);
    context.fillStyle = "#334155";
    for (let tick = 0; tick <= 4; tick++) {
      context.textAlign = tick === 0 ? "left" : tick === 4 ? "right" : "center";
      const time = range.start + range.span * tick / 4;
      context.fillText(global.HA.format.fmtDur(time), labelWidth + plotWidth * tick / 4, 17);
    }
  }

  function describe(event) {
    const cpu = plottedCpus[Math.floor((event.offsetY - axisHeight) / laneHeight)];
    if (cpu === undefined || event.offsetX < labelWidth) return;
    const range = getWindow();
    const time = range.start + range.span * (event.offsetX - labelWidth) / (canvas.clientWidth - labelWidth);
    const interval = lanes.get(cpu).find(([, start, end]) => start <= time && end > time);
    const output = el("timelineDetail");
    if (!interval) { output.textContent = ""; return; }
    const [, start, end, pid, irq] = interval;
    const label = irq ? `中断 ${irq}` : pid === 0 ? "空闲" : `${names.get(pid) || "线程"} · PID ${pid}`;
    const fmt = global.HA.format.fmtDur;
    output.textContent = `CPU ${cpu} · ${label} · ${fmt(start)} – ${fmt(end)} · 持续 ${fmt(end - start)}`;
  }

  function changeZoom(value) {
    const center = getWindow().start + getWindow().span / 2;
    zoom = Math.max(1, Math.min(value, 1024));
    const span = duration / zoom;
    position = zoom === 1 ? 0 : Math.max(0, Math.min(1, (center - span / 2) / (duration - span)));
    render();
  }

  function init() {
    canvas = el("cpuTimeline");
    canvas.addEventListener("pointermove", describe);
    canvas.addEventListener("pointerleave", () => { el("timelineDetail").textContent = ""; });
    el("timelineZoomIn").onclick = () => changeZoom(zoom * 2);
    el("timelineZoomOut").onclick = () => changeZoom(zoom / 2);
    el("timelineReset").onclick = () => changeZoom(1);
    el("timelinePrevCpu").onclick = () => { cpuPage--; render(); };
    el("timelineNextCpu").onclick = () => { cpuPage++; render(); };
    el("timelinePosition").oninput = event => { position = Number(event.target.value) / 1000; render(); };
    global.addEventListener("resize", render);
  }

  function update(source, thread, cpu) {
    if (source !== result) rebuild(source);
    if (cpu !== cpuFilter) cpuPage = 0;
    result = source;
    activePids = new Set((thread.pids || []).map(pid => pid.pid));
    cpuFilter = cpu;
    render();
  }

  global.HA.timeline = { init, update };
})(globalThis);
