import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { connectServer, callTool, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { addSchedulerGroup, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

function pageInput(html) {
  return JSON.parse(html.match(/<script id="scheduler-input" type="application\/json">([\s\S]*?)<\/script>/)[1]);
}

test("独立调度页内置 P/D 日志、请求负载、实测和图表，MCP 资源与工作台使用同一页面", fixtureOptions.scheduler, async t => {
  const root = await makeTempRoot();
  await addSchedulerGroup(root, "sched", { mode: "disagg" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "sched" } });
  t.after(async () => { await transport.close(); await removeTempRoot(root); });
  const { data } = await callTool(client, "get_scheduler_simulator");
  assert.equal(data.ok, true);
  assert.equal(data.group, "sched");
  assert.equal(data.nReqs, 168);
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(page.mimeType, "text/html");
  assert.doesNotMatch(page.text, /<script src=|<link rel="stylesheet"|window\.parent|postMessage/);
  for (const id of ["p_mnbt", "p_clientC", "gantt", "cards"]) assert.ok(page.text.includes(`id="${id}"`), id);
  const input = pageInput(page.text);
  assert.equal(input.pdMode, "disagg");
  assert.equal(input.plot.requests.length, 168);
  assert.equal(input.logP.found.tp, 2);
  assert.equal(input.logD.found.tp, 2);
  assert.ok(input.stats.data.tpot.mean > 0);

  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const response = await fetch(url + "/run", {
    method: "POST", headers: { authorization: "Bearer " + TEST_HTTP_TOKEN },
    body: JSON.stringify({ tool: "get_scheduler_simulator", args: {} }),
  });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).html, page.text);
});

test("独立调度页无数据根时可本地导入，显式无效组返回错误", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data } = await callTool(client, "get_scheduler_simulator");
  assert.equal(data.ready, false);
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(pageInput(page.text).plot, null);
  assert.match(page.text, /id="filePlot"/);
  assert.equal((await callTool(client, "get_scheduler_simulator", { group: "unknown" })).data.error.code, "missing_data_root");
});
