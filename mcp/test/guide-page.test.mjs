import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { connectServer, callTool, TEST_HTTP_TOKEN } from "./helpers.mjs";

test("使用说明和案例无需数据根，工作台和 MCP 资源打开同一张离线图文页", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data } = await callTool(client, "get_usage_guide");
  assert.equal(data.ok, true);
  const { resources } = await client.listResources();
  assert.ok(resources.some(item => item.uri === data.artifact.uri));
  const { contents: [page] } = await client.readResource({ uri: data.artifact.uri });
  assert.equal(page.mimeType, "text/html");
  assert.doesNotMatch(page.text, /<script src=|<link rel="stylesheet"|src="img\/|window\.parent|postMessage/);
  assert.ok((page.text.match(/src="data:image\/png;base64,/g) || []).length >= 20);
  for (const chapter of ["groups", "profiling", "workload", "scheduler", "host", "model-structure", "kv", "daily", "assistant", "scenarios"]) {
    assert.ok(page.text.includes(`id="${chapter}"`), chapter);
    assert.ok(page.text.includes(`href="#${chapter}"`), chapter);
  }
  assert.match(page.text, /get_host_analyzer/);
  assert.match(page.text, /search_community_prs/);

  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const response = await fetch(url + "/run", {
    method: "POST", headers: { authorization: "Bearer " + TEST_HTTP_TOKEN },
    body: JSON.stringify({ tool: "get_usage_guide", args: {} }),
  });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).html, page.text);
  const workbench = await readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");
  assert.match(workbench, /id="guide">使用说明和案例/);
  assert.match(workbench, /el\("guide"\)\.onclick[^\n]+get_usage_guide/);
});
