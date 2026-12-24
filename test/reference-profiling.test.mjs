import test from "node:test";
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import path from "node:path";
import { connectServer, callTool } from "./helpers.mjs";
import {
  addWebLinkCsvGroup,
  makeTempRoot,
  removeTempRoot,
  writeManifest,
} from "./fixtures.mjs";

test("Profiling 引用授权目录原地读取，不复制到数据组", async (t) => {
  const dataRoot = await makeTempRoot();
  const referenceRoot = await makeTempRoot();
  t.after(async () => {
    await removeTempRoot(dataRoot);
    await removeTempRoot(referenceRoot);
  });
  const donor = await addWebLinkCsvGroup(dataRoot, "donor", "whole");
  await fsp.rename(path.join(donor, "profiling"), path.join(referenceRoot, "profiling"));
  await fsp.rm(donor, { recursive: true, force: true });
  await writeManifest(dataRoot, "ref", { name: "引用 Profiling" });

  const { client, transport } = await connectServer({
    env: {
      PAE_MCP_DATA_ROOT: dataRoot,
      PAE_MCP_GROUP: "ref",
      PAE_BRIDGE_REFERENCE_ROOTS: referenceRoot,
    },
  });
  t.after(() => transport.close());

  const state = await callTool(client, "get_workbench");
  assert.equal(state.result.isError, undefined, state.text);
  assert.equal(state.data.reference_roots.length, 1);
  assert.equal(state.data.reference_roots[0].path, undefined, "工作台不暴露引用根绝对路径");
  const rootId = state.data.reference_roots[0].id;

  const mounted = await callTool(client, "manage_workbench", {
    action: "reference",
    group: "ref",
    slot: "profiling",
    root_id: rootId,
    path: "profiling",
  });
  assert.equal(mounted.result.isError, undefined, mounted.text);
  assert.equal(mounted.data.groups[0].mounts.profiling, "profiling");

  const groupFiles = await fsp.readdir(path.join(dataRoot, "ref"));
  assert.deepEqual(groupFiles, ["pae-group.json"], "引用模式不能复制 Profiling 文件");
  const manifest = JSON.parse(await fsp.readFile(path.join(dataRoot, "ref", "pae-group.json"), "utf8"));
  assert.equal(manifest.profiling.mode, "reference");
  assert.equal(manifest.profiling.root_id, rootId);
  assert.equal(manifest.profiling.path, "profiling");
  assert.equal(JSON.stringify(manifest).includes(referenceRoot), false, "清单不保存授权根绝对路径");

  const overview = await callTool(client, "get_overview", { group: "ref" });
  assert.equal(overview.result.isError, undefined, overview.text);
  assert.equal(overview.data.ok, true);
  assert.ok(overview.data.cards.length > 0);
  assert.equal(JSON.stringify(overview.data).includes(referenceRoot), false, "分析结果不泄漏绝对路径");

  const unmounted = await callTool(client, "manage_workbench", {
    action: "unmount",
    group: "ref",
    slot: "profiling",
  });
  assert.equal(unmounted.result.isError, undefined, unmounted.text);
  await fsp.access(path.join(referenceRoot, "profiling"));
});

test("Profiling 引用拒绝未授权根目录和路径穿越", async () => {
  const dataRoot = await makeTempRoot();
  const allowedRoot = await makeTempRoot();
  const otherRoot = await makeTempRoot();
  await writeManifest(dataRoot, "ref", { name: "引用校验" });
  const { client, transport } = await connectServer({
    env: {
      PAE_MCP_DATA_ROOT: dataRoot,
      PAE_MCP_GROUP: "ref",
      PAE_BRIDGE_REFERENCE_ROOTS: allowedRoot,
    },
  });
  try {
    const state = await callTool(client, "get_workbench");
    const rootId = state.data.reference_roots[0].id;
    const traversal = await callTool(client, "manage_workbench", {
      action: "reference",
      group: "ref",
      slot: "profiling",
      root_id: rootId,
      path: "../outside",
    });
    assert.equal(traversal.result.isError, true);
    assert.equal(traversal.data.error.code, "invalid_argument");

    const unauthorized = await callTool(client, "manage_workbench", {
      action: "reference",
      group: "ref",
      slot: "profiling",
      root_id: "0000000000000000",
      path: otherRoot,
    });
    assert.equal(unauthorized.result.isError, true);
    assert.equal(unauthorized.data.error.code, "reference_root_not_allowed");
  } finally {
    await transport.close();
    await removeTempRoot(dataRoot);
    await removeTempRoot(allowedRoot);
    await removeTempRoot(otherRoot);
  }
});

test("工作台显示引用已有 Profiling 目录入口", async () => {
  const source = await fsp.readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");
  assert.match(source, /引用已有 Profiling 目录/);
  assert.match(source, /return manage\("reference",item\.group/);
  assert.match(source, /不复制、不上传文件/);
});
