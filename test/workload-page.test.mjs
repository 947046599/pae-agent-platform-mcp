import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";
import { connectServer, callTool, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { addWebLinkCsvGroup, addProfilingZip, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

function pageInput(html) {
  return JSON.parse(html.match(/<script id="workload-input" type="application\/json">([\s\S]*?)<\/script>/)[1]);
}

test("MCP 资源与工作台打开同一独立负载分析页，保留多卡明细和原有交互", async t => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "multi", "run");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "multi" } });
  t.after(async () => { await transport.close(); await removeTempRoot(root); });
  const { data } = await callTool(client, "get_workload_analyzer");
  assert.equal(data.ok, true);
  assert.equal(data.group, "multi");
  assert.equal(data.cards, 2);
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(page.mimeType, "text/html");
  assert.doesNotMatch(page.text, /<script src=|<link rel="stylesheet"|window\.parent|\/agent\//);
  for (const id of ["summbar", "archBox", "drawer", "tblFilter", "btnDlCsv", "btnAdd"]) {
    assert.ok(page.text.includes(`id="${id}"`), id);
  }
  const input = pageInput(page.text);
  assert.equal(input.form, "run");
  assert.deepEqual(input.ranks.map(rank => rank.pp), [0, 1]);
  for (const rank of input.ranks) assert.match(gunzipSync(Buffer.from(rank.csv, "base64")).toString(), /Start Time\(us\)/);

  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const response = await fetch(url + "/run", {
    method: "POST", headers: { authorization: "Bearer " + TEST_HTTP_TOKEN },
    body: JSON.stringify({ tool: "get_workload_analyzer", args: {} }),
  });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).html, page.text);

  await t.test("独立负载分析页加载采集 ZIP", fixtureOptions.profiling, async () => {
    await addProfilingZip(root, "zip", { realFixture: true });
    const zipped = await callTool(client, "get_workload_analyzer", { group: "zip" });
    const { contents: [zipPage] } = await client.readResource({ uri: zipped.data.artifact.uri });
    assert.equal(pageInput(zipPage.text).form, "whole");
    assert.match(gunzipSync(Buffer.from(pageInput(zipPage.text).ranks[0].csv, "base64")).toString(), /AivKernel/);
  });
});

test("没有数据根仍可打开离线导入页，显式指定的无效组会报错", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data } = await callTool(client, "get_workload_analyzer");
  assert.equal(data.ready, false);
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.deepEqual(pageInput(page.text).ranks, []);
  assert.equal((await callTool(client, "get_workload_analyzer", { group: "unknown" })).data.error.code, "missing_data_root");
});

test("无分层代表卡时默认展示首张可用卡的整份算子明细", async () => {
  const ui = await readFile(new URL("../runtime/workload-analysis/js/ui.js", import.meta.url), "utf8");
  let selection;
  const mount = runInNewContext(ui.slice(ui.indexOf("  function liveModelOf("), ui.indexOf("  /** seg 到达")) + ";mount", {
    app: { _list: [] }, renderLegend() {}, renderGallery() {}, renderSummary() {},
    $: () => ({ classList: { add() {} }, style: {} }),
    setSel: value => { selection = value; },
  });
  const rec = { form: "run", stages: [{ repKey: null }], ranks: [{ key: "missing" }, { key: "card-2" }] };
  mount({ rec, segs: new Map([["card-2", { mode: "flat" }]]) });
  assert.equal(selection.rk, "card-2");
  assert.equal(selection.kind, "file");
});
