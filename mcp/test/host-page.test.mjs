import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { gzipSync } from "node:zlib";
import { createRequire } from "node:module";
import { connectServer, callTool, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { addHostGroup, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

const require = createRequire(import.meta.url);
const analyzer = require("../runtime/host-analysis/js/analyzer.js");
const pageInput = html => JSON.parse(html.match(/<script id="host-input" type="application\/json">([\s\S]*?)<\/script>/)[1]);

test("时间线保留真实 CPU 运行区间和中断，gzip 输入与明文口径一致", async () => {
  const source = await readFile(new URL("./fixtures/sample.ftrace", import.meta.url));
  const plain = await analyzer.analyzeFile(new File([source], "sample.ftrace"), { timeline: true });
  const zipped = await analyzer.analyzeFile(new File([gzipSync(source)], "sample.ftrace.gz"), { timeline: true });
  assert.deepEqual(zipped.timeline, plain.timeline);
  const intervals = plain.timeline.intervals;
  assert.ok(intervals.some(([cpu, start, end, pid]) => cpu === 0 && end > start && pid === 100));
  assert.ok(intervals.some(([, , , , irq]) => irq));
  const thread = plain.threads.find(thread => thread.comm === "python");
  const pids = new Set(thread.pids.map(pid => pid.pid));
  const total = intervals.filter(([, , , pid, irq]) => !irq && pids.has(pid))
    .reduce((sum, [, start, end]) => sum + end - start, 0);
  assert.ok(Math.abs(total - thread.runningUs) < 0.01);
});

test("工作台与 MCP 资源共享独立 Host 页面", async t => {
  const root = await makeTempRoot();
  await addHostGroup(root, "trace", "sample.ftrace");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "trace" } });
  t.after(async () => { await transport.close(); await removeTempRoot(root); });
  const { data } = await callTool(client, "get_host_analyzer");
  assert.equal(data.ready, true);
  assert.equal(data.group, "trace");
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(page.mimeType, "text/html");
  assert.doesNotMatch(page.text, /<script src=|<link rel="stylesheet"|window\.parent|\/api\/v1\//);
  for (const id of ["threadList", "cpuSel", "cpuTimeline", "pidRows", "chartPid"]) assert.match(page.text, new RegExp(`id="${id}"`));
  const input = pageInput(page.text);
  assert.equal(input.result.file, "sample.ftrace");
  assert.ok(input.result.threads.some(thread => thread.comm === "python"));
  assert.ok(input.result.timeline.intervals.length > 0);

  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const response = await fetch(url + "/run", {
    method: "POST", headers: { authorization: "Bearer " + TEST_HTTP_TOKEN },
    body: JSON.stringify({ tool: "get_host_analyzer", args: {} }),
  });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).html, page.text);

  await t.test("独立 Host 页面显示 xlsx 统计", fixtureOptions.hostTable, async () => {
    await addHostGroup(root, "table", "cpu_trace_all.host-analysis.xlsx");
    const table = await callTool(client, "get_host_analyzer", { group: "table" });
    const { contents: [tablePage] } = await client.readResource({ uri: table.data.artifact.uri });
    assert.equal(table.data.ready, true);
    assert.equal(pageInput(tablePage.text).result.timeline, undefined);
    assert.equal(pageInput(tablePage.text).result.format, "xlsx");
  });
});

test("没有数据根时可打开 Host 文件导入页", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data } = await callTool(client, "get_host_analyzer");
  assert.equal(data.ready, false);
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(pageInput(page.text).result, null);
  assert.match(page.text, /id="fileInput"/);
});
