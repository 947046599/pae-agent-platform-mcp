import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import path from "node:path";
import { connectServer, callTool } from "./helpers.mjs";
import { addHostGroup, hasAbsolutePath, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

test("Host ftrace 保留运行、抢占、中断和迁移统计", async t => {
  const root = await makeTempRoot();
  await addHostGroup(root, "ftrace", "sample.ftrace");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const ft = await callTool(client, "get_host_context", { group: "ftrace" });
    assert.equal(ft.result.isError, undefined, ft.text);
    assert.equal(ft.data.ok, true);
    assert.equal(ft.data.ready, true);
    assert.equal(ft.data.format, "ftrace");
    assert.equal(ft.data.file, "sample.ftrace");
    assert.ok(ft.data.summary.threadCount > 0);
    assert.ok(ft.data.selected && typeof ft.data.selected.runningUs === "number");
    assert.ok(ft.data.top.length > 0);
    const row = ft.data.top[0];
    for (const key of ["comm", "runningUs", "preemptUs", "resourceUs", "irqUs", "switches", "migrations"]) {
      assert.ok(row[key] !== undefined, `缺少字段 ${key}`);
    }
    assert.equal(hasAbsolutePath(ft.data), false);
    assert.equal(JSON.stringify(ft.data).includes("pids"), false);
    assert.ok(JSON.stringify(ft.data).length < 40000);

    await t.test("Host xlsx 保留线程统计", fixtureOptions.hostTable, async () => {
      await addHostGroup(root, "xlsx", "cpu_trace_all.host-analysis.xlsx");
      const xl = await callTool(client, "get_host_context", { group: "xlsx" });
      assert.equal(xl.result.isError, undefined, xl.text);
      assert.equal(xl.data.ok, true);
      assert.equal(xl.data.ready, true);
      assert.equal(xl.data.format, "xlsx");
      assert.ok(xl.data.summary.threadCount > 0);
      assert.ok(xl.data.top.length > 0);
      assert.ok(xl.data.top[0].switches !== undefined && xl.data.top[0].migrations !== undefined);
      assert.equal(hasAbsolutePath(xl.data), false);
    });
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("Host 缺失与解析失败返回可读错误", async () => {
  const root = await makeTempRoot();
  const empty = path.join(root, "empty");
  await fsp.mkdir(empty, { recursive: true });
  await fsp.writeFile(path.join(empty, "pae-group.json"), JSON.stringify({ name: "空组" }), "utf8");
  const broken = path.join(root, "broken");
  await fsp.mkdir(path.join(broken, "host"), { recursive: true });
  await fsp.writeFile(path.join(broken, "pae-group.json"), JSON.stringify({
    name: "坏文件组",
    host: { path: "host/bad.ftrace", name: "bad.ftrace" },
  }), "utf8");
  await fsp.writeFile(path.join(broken, "host", "bad.ftrace"), "这不是任何 trace 格式\n", "utf8");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const miss = await callTool(client, "get_host_context", { group: "empty" });
    assert.equal(miss.result.isError, true);
    assert.equal(miss.data.error.code, "missing_data");
    assert.match(miss.data.error.message, /未挂载 Host/);
    const bad = await callTool(client, "get_host_context", { group: "broken" });
    assert.equal(bad.result.isError, true);
    assert.equal(bad.data.error.code, "host_parse_failed");
    assert.match(bad.data.error.message, /解析失败/);
    const outside = await callTool(client, "get_host_context", { group: "broken", groupName: "../empty" });
    assert.equal(outside.result.isError, true);
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});
