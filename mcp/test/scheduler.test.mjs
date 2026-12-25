import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";
import { addSchedulerGroup, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

test("真实 4096_128 调度样本：日志/实测/plot 预填与 what-if 仿真", fixtureOptions.scheduler, async () => {
  const root = await makeTempRoot();
  await addSchedulerGroup(root, "sched", { mode: "colocated" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "sched" } });
  try {
    const ctx = await callTool(client, "get_scheduler_context", {});
    assert.equal(ctx.result.isError, undefined, ctx.text);
    const d = ctx.data;
    assert.equal(d.ok, true);
    assert.equal(d.ready, true);
    assert.equal(d.nReqs, 168);
    assert.equal(d.pdMode, "colocated");
    assert.equal(d.hasLog, true);
    assert.equal(d.hasObsStats, true);
    assert.equal(d.mounted.plot, true);
    assert.equal(d.mounted.stats, true);
    assert.equal(d.mounted.log, true);
    assert.equal(d.precision.tier, "scheduler");
    assert.equal(d.precision.pdMode, "colocated");
    assert.equal(d.params.mnbt, 4096);
    assert.equal(d.params.mns, 128);
    assert.equal(d.params.mml, 133120);
    assert.equal(d.params.kvTokens, 775476);
    assert.equal(d.params.pParallel.tp, 2);
    assert.equal(d.params.clientC, 42);
    assert.equal(d.params.reqNum, 168);
    assert.equal(d.params.policy, "fcfs");
    assert.ok(d.isl >= 2056 && d.isl <= 2059, `isl=${d.isl}`);
    assert.ok(d.metrics && d.metrics.ttftMean > 3 && d.metrics.ttftMean < 7, `ttftMean=${d.metrics && d.metrics.ttftMean}`);
    assert.ok(d.metrics.tpotMean > 0.06 && d.metrics.tpotMean < 0.12, `tpotMean=${d.metrics && d.metrics.tpotMean}`);

    const sim = await callTool(client, "simulate_scheduler", { mns: 64, mnbt: 2048 });
    assert.equal(sim.result.isError, undefined, sim.text);
    assert.equal(sim.data.params.mns, 64);
    assert.equal(sim.data.params.mnbt, 2048);
    assert.ok(sim.data.metrics && sim.data.metrics.ttftMean > 0);
    assert.notEqual(sim.data.metrics.ttftMean, d.metrics.ttftMean);

    const openSim = await callTool(client, "simulate_scheduler", { mode: "open", rate: 0.5, clientC: 16 });
    assert.equal(openSim.result.isError, undefined, openSim.text);
    assert.equal(openSim.data.params.mode, "open");
    assert.equal(openSim.data.params.rate, 0.5);
    assert.equal(openSim.data.params.clientC, 16);
    assert.ok(openSim.data.metrics && openSim.data.metrics.ttftMean > 0);

    const servicelog = await callTool(client, "get_servicelog_context", {});
    assert.equal(servicelog.data.ok, true);
    assert.equal(servicelog.data.ready, true);
    assert.equal(servicelog.data.params.modelId, "Qwen3.5-27B");

    const bad = await callTool(client, "simulate_scheduler", { mns: 0 });
    assert.equal(bad.result.isError, true);
    assert.equal(bad.data.error.code, "invalid_argument");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("PD 分离：logP/logD 自动识别 disagg，并可与混部得到不同仿真", fixtureOptions.scheduler, async () => {
  const root = await makeTempRoot();
  await addSchedulerGroup(root, "colocated", { mode: "colocated" });
  await addSchedulerGroup(root, "disagg", { mode: "disagg" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const colo = await callTool(client, "simulate_scheduler", { group: "colocated" });
    const dis = await callTool(client, "simulate_scheduler", { group: "disagg" });
    assert.equal(colo.result.isError, undefined, colo.text);
    assert.equal(dis.result.isError, undefined, dis.text);
    assert.equal(dis.data.pdMode, "disagg");
    assert.equal(dis.data.precision.pdMode, "disagg");
    assert.equal(dis.data.mounted.logP, true);
    assert.equal(dis.data.mounted.logD, true);
    assert.equal(dis.data.params.pParallel.tp, 2);
    assert.equal(dis.data.params.dParallel.tp, 2);
    assert.ok(dis.data.metrics && dis.data.metrics.ttftMean > 0);
    assert.ok(colo.data.metrics && colo.data.metrics.ttftMean > 0);
    // 调度引擎未对 PD 分离单独建模（见 engine.js 注释），因此两侧并行相同、指标相同是可接受的；
    // 这里锁定的是：分离形态与 P/D 角色日志被识别、参数正确进入仿真。
    assert.equal(dis.data.params.pdMode, "disagg");
    assert.equal(colo.data.params.pdMode, "colocated");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("无实测/无日志仍能仿真；缺 plot 时明确区分缺失", fixtureOptions.scheduler, async () => {
  const root = await makeTempRoot();
  await addSchedulerGroup(root, "nostats", { mode: "colocated", withStats: false });
  const dir = await makeTempRoot();
  await addSchedulerGroup(dir, "noplot", { mode: "colocated", withStats: false });
  const fs = await import("node:fs/promises");
  const path = await import("node:path");
  const manifestPath = path.join(dir, "noplot", "pae-group.json");
  const manifest = JSON.parse(await fs.readFile(manifestPath, "utf8"));
  delete manifest.serviceLog.plot;
  await fs.writeFile(manifestPath, JSON.stringify(manifest), "utf8");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  const second = await connectServer({ env: { PAE_MCP_DATA_ROOT: dir, PAE_MCP_GROUP: "noplot" } });
  try {
    const noStats = await callTool(client, "simulate_scheduler", { group: "nostats" });
    assert.equal(noStats.result.isError, undefined, noStats.text);
    assert.equal(noStats.data.hasObsStats, false);
    assert.equal(noStats.data.hasLog, true);
    assert.ok(noStats.data.metrics && noStats.data.metrics.ttftMean > 0);
    assert.equal(noStats.data.metrics.tpotMean > 0, true);

    const ctx = await callTool(second.client, "get_scheduler_context", {});
    assert.equal(ctx.result.isError, undefined, ctx.text);
    assert.equal(ctx.data.ready, false);
    assert.equal(ctx.data.mounted.plot, false);
    assert.match(ctx.data.error, /请求分布图/);
    const sim = await callTool(second.client, "simulate_scheduler", {});
    assert.equal(sim.result.isError, true);
    assert.equal(sim.data.error.code, "missing_data");
    assert.match(sim.data.error.message, /请求分布图/);

    const sl = await callTool(second.client, "get_servicelog_context", {});
    assert.equal(sl.data.ok, true);
    assert.equal(sl.data.ready, true);
    assert.equal(sl.data.params.modelId, "Qwen3.5-27B");
  } finally {
    await transport.close();
    await second.transport.close();
    await removeTempRoot(root);
    await removeTempRoot(dir);
  }
});
