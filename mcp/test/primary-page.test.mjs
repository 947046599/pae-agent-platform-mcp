import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import { createHttpServer } from "../src/http-server.js";
import { getWorkbenchContext } from "../src/lib/workbench-context.js";
import { callTool } from "../src/server.js";
import fsp from "node:fs/promises";
import path from "node:path";
import vm from "node:vm";
import { addWebLinkCsvGroup, makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";
import { configureReferenceRootStore } from "../src/reference-roots.js";

async function listen(server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return server.address().port;
}

test("本地桥代理原页面并注入自动上报上下文脚本", async t => {
  const upstream = http.createServer((req, res) => {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end("<!doctype html><html><body><div id=\"original-page\">原页面</div></body></html>");
  });
  const upstreamPort = await listen(upstream);
  const bridge = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
    primaryFrontendUrl: `http://127.0.0.1:${upstreamPort}`,
  });
  t.after(async () => {
    await bridge.close();
    await new Promise(resolve => {
      upstream.close(resolve);
      upstream.closeAllConnections?.();
    });
  });

  const page = await fetch(`http://127.0.0.1:${bridge.port}/`);
  const html = await page.text();
  assert.equal(page.status, 200);
  assert.match(html, /id="original-page"/);
  assert.match(html, /\/local-api\/page-bridge\.js/);

  const script = await fetch(`http://127.0.0.1:${bridge.port}/local-api/page-bridge.js`);
  assert.equal(script.status, 200);
  assert.match(script.headers.get("content-type"), /javascript/);
  assert.match(await script.text(), /\/local-api\/context/);

  const snapshot = {
    tab_id: "e".repeat(32),
    sequence: 1,
    page: "kv-calculator",
    visible: false,
    activate: false,
    group: "w",
    page_state: { ready: true, params: { model: "Qwen3-32B", tp: 2 }, result: null },
  };
  const reported = await fetch(`http://127.0.0.1:${bridge.port}/local-api/context`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(snapshot),
  });
  assert.equal(reported.status, 200);
  const context = getWorkbenchContext();
  assert.equal(context.status, "background");
  assert.equal(context.page.id, "kv-calculator");
  assert.equal(context.group, "w");
});

test("原页面代理只允许环回绑定", async () => {
  await assert.rejects(
    () => createHttpServer({
      host: "0.0.0.0",
      port: 0,
      authMode: "bearer",
      token: "test-token",
      mcpEnabled: false,
      primaryFrontendUrl: "http://127.0.0.1:3000",
    }),
    /环回绑定/,
  );
});

test("本地数据组 API 与 MCP 读取同一份组状态", async t => {
  const root = await makeTempRoot();
  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  process.env.PAE_MCP_DATA_ROOT = root;
  const bridge = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
  });
  t.after(async () => {
    await bridge.close();
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    await removeTempRoot(root);
  });
  const base = `http://127.0.0.1:${bridge.port}`;
  const created = await fetch(base + "/local-api/groups", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ id: "gtest", name: "测试组" }),
  });
  assert.equal(created.status, 200);
  assert.equal((await created.json()).group.name, "测试组");

  const renamed = await fetch(base + "/local-api/groups/gtest", {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: "改名组" }),
  });
  assert.equal(renamed.status, 200);
  assert.equal((await renamed.json()).group.name, "改名组");

  const listed = await callTool("list_data_groups", {});
  assert.equal(listed.isError, false);
  assert.equal(listed.result.ok, true);
  assert.ok(listed.result.groups.some(group => group.group === "gtest" && group.name === "改名组"));
});

test("本地组 API 可上传小文件到用户电脑数据根", async t => {
  const root = await makeTempRoot();
  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  process.env.PAE_MCP_DATA_ROOT = root;
  const bridge = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
  });
  t.after(async () => {
    await bridge.close();
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    await removeTempRoot(root);
  });
  const base = `http://127.0.0.1:${bridge.port}`;
  await fetch(base + "/local-api/groups", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ id: "gupload", name: "上传组" }),
  });
  const uploaded = await fetch(
    base + "/local-api/groups/gupload/upload?slot=log&name=service.log",
    {
      method: "POST",
      headers: { "content-type": "text/plain" },
      body: "max_num_batched_tokens=4096\nmax_num_seqs=64\n",
    },
  );
  assert.equal(uploaded.status, 200);
  const uploadedData = await uploaded.json();
  assert.equal(uploadedData.group.members.scheduler.log, "service.log", "上传响应直接返回真实挂载");
  const grouped = await fetch(base + "/local-api/groups");
  const groupedData = await grouped.json();
  assert.equal(
    groupedData.records.find(group => group.id === "gupload").members.scheduler.log,
    "service.log",
    "列表以挂载清单为准，不采用旧 clientState",
  );
  const workbench = await callTool("get_workbench", {});
  assert.equal(workbench.isError, false);
  const group = workbench.result.groups.find(item => item.group === "gupload");
  assert.equal(group.mounts.log, "service.log");

  const removed = await fetch(base + "/local-api/groups/gupload/mount/log", { method: "DELETE" });
  assert.equal(removed.status, 200);
  const removedData = await removed.json();
  assert.equal(removedData.records.find(item => item.id === "gupload").members.scheduler.log, null);
  const workbenchAfter = await callTool("get_workbench", {});
  const groupAfter = workbenchAfter.result.groups.find(item => item.group === "gupload");
  assert.equal(groupAfter.mounts.log, undefined, "桥侧卸载后 MCP 不再看到日志");
});

test("本地组 API 暴露授权引用根但不暴露绝对路径", async t => {
  const root = await makeTempRoot();
  const previous = process.env.PAE_BRIDGE_REFERENCE_ROOTS;
  process.env.PAE_BRIDGE_REFERENCE_ROOTS = root;
  const bridge = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
  });
  t.after(async () => {
    await bridge.close();
    if (previous === undefined) delete process.env.PAE_BRIDGE_REFERENCE_ROOTS;
    else process.env.PAE_BRIDGE_REFERENCE_ROOTS = previous;
    await removeTempRoot(root);
  });
  const response = await fetch(`http://127.0.0.1:${bridge.port}/local-api/reference-roots`);
  assert.equal(response.status, 200);
  const data = await response.json();
  assert.equal(data.ok, true);
  assert.equal(data.roots.length, 1);
  assert.match(data.roots[0].id, /^[a-f0-9]{16}$/);
  assert.equal(data.roots[0].path, undefined);
});

test("工作台直接选择 Profiling 目录并持久化为授权引用", async t => {
  const dataRoot = await makeTempRoot();
  const donorRoot = await makeTempRoot();
  const selectedParent = await makeTempRoot();
  const donor = await addWebLinkCsvGroup(donorRoot, "donor", "whole");
  const selected = path.join(selectedParent, "profiling");
  await fsp.rename(path.join(donor, "profiling"), selected);
  await writeManifest(dataRoot, "picked", { name: "直接选择" });
  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  process.env.PAE_MCP_DATA_ROOT = dataRoot;
  configureReferenceRootStore(path.join(dataRoot, ".reference-roots.json"));
  const bridge = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
    directoryPicker: async () => selected,
  });
  t.after(async () => {
    configureReferenceRootStore(null);
    await bridge.close();
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    await removeTempRoot(dataRoot);
    await removeTempRoot(donorRoot);
    await removeTempRoot(selectedParent);
  });
  const base = `http://127.0.0.1:${bridge.port}`;
  const selectedResponse = await fetch(
    base + "/local-api/groups/picked/select-reference",
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ slot: "profiling" }),
    },
  );
  const selectedPayload = await selectedResponse.json();
  assert.equal(selectedResponse.status, 200);
  assert.equal(selectedPayload.selected_root.name, "profiling");
  assert.equal(selectedPayload.selected_root.path, undefined);
  assert.equal(JSON.stringify(selectedPayload).includes(selectedParent), false);
  assert.equal(
    selectedPayload.records.find(record => record.id === "picked").members.profiling,
    "profiling",
  );
  const manifest = JSON.parse(
    await fsp.readFile(path.join(dataRoot, "picked", "pae-group.json"), "utf8"),
  );
  assert.equal(manifest.profiling.mode, "reference");
  assert.equal(manifest.profiling.path, ".");
  assert.equal(JSON.stringify(manifest).includes(selectedParent), false);
  const roots = await fetch(base + "/local-api/reference-roots").then(response => response.json());
  assert.equal(roots.roots.length, 1);
  assert.equal(roots.roots[0].path, undefined);
  configureReferenceRootStore(path.join(dataRoot, ".reference-roots.json"));
  const reloadedRoots = await fetch(base + "/local-api/reference-roots").then(response => response.json());
  assert.equal(reloadedRoots.roots.length, 1, "桥重启后仍能恢复用户直接选择的目录");
});

test("嵌入 iframe 不重复上报并抢占页面上下文", async () => {
  const source = await fsp.readFile(
    new URL("../runtime/local-page-bridge.js", import.meta.url),
    "utf8",
  );
  let fetchCount = 0;
  const child = {
    parent: {},
    location: { hash: "#workload-analysis", search: "?embed=1" },
    crypto: { getRandomValues: (bytes) => bytes.fill(1) },
    document: { hidden: false, addEventListener: () => {} },
    addEventListener: () => {},
    fetch: () => {
      fetchCount++;
      return Promise.resolve();
    },
  };
  child.window = child;
  vm.runInNewContext(source, {
    window: child,
    crypto: child.crypto,
    location: child.location,
    document: child.document,
    fetch: child.fetch,
    setInterval: () => 1,
    setTimeout: (callback) => callback(),
  });
  assert.equal(fetchCount, 0);
});
