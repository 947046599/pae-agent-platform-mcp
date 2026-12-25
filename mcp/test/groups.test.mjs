import test from "node:test";
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import path from "node:path";
import { connectServer, callTool, assertNoAbsolutePath } from "./helpers.mjs";
import { makeTempRoot, removeTempRoot } from "./fixtures.mjs";

test("数据组清单符号链接指向组外时拒绝读取且不泄漏路径", async (t) => {
  const root = await makeTempRoot();
  const outsideManifest = path.join(root, "outside-manifest.json");
  await fsp.writeFile(outsideManifest, JSON.stringify({ name: "外部清单" }), "utf8");
  const groupDir = path.join(root, "escapelink");
  await fsp.mkdir(groupDir, { recursive: true });
  try {
    await fsp.symlink(outsideManifest, path.join(groupDir, "pae-group.json"), "file");
  } catch (error) {
    if (!error || !["EPERM", "EACCES", "ENOTSUP", "EINVAL"].includes(error.code)) {
      await removeTempRoot(root);
      throw error;
    }
    const outsideDir = path.join(root, "outside-manifest-dir");
    await fsp.mkdir(outsideDir, { recursive: true });
    try {
      await fsp.symlink(outsideDir, path.join(groupDir, "pae-group.json"), "junction");
    } catch (secondError) {
      await removeTempRoot(root);
      if (secondError && ["EPERM", "EACCES", "ENOTSUP", "EINVAL"].includes(secondError.code)) {
        t.skip("当前环境没有创建符号链接或目录联接的权限");
        return;
      }
      throw secondError;
    }
  }
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const result = await callTool(client, "get_host_context", { group: "escapelink" });
    assert.equal(result.result.isError, true, result.text);
    assert.equal(result.data.error.code, "path_outside_root");
    assertNoAbsolutePath(result.data, "清单越界错误");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});
