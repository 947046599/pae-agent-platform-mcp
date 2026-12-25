import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";
import {
  addMultiCardProfilingDir, addProfilingZip, addWebLinkCsvGroup, hasAbsolutePath, makeTempRoot, removeTempRoot,
} from "./fixtures.mjs";

const REAL_ZIP = {
  realFixture: true,
};

test("真实 Profiling zip：overview/hot_ops/host_apis/模块与错误路径", fixtureOptions.profiling, async () => {
  const root = await makeTempRoot();
  await addProfilingZip(root, "fixture", { ...REAL_ZIP });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "fixture" } });
  try {
    const groups = await callTool(client, "list_data_groups", {});
    assert.equal(groups.data.ok, true);
    assert.equal(groups.data.groups.length, 1);

    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.ok, true);
    assert.equal(overview.data.model, "GLM5.1");
    assert.equal(overview.data.layers, 78);
    assert.equal(overview.data.form, "whole");
    assert.equal(overview.data.cards.length, 1);
    assert.equal(overview.data.cards[0].key, "whole");
    assert.equal(overview.data.cards[0].loaded, true);
    assert.equal(overview.data.phases.nPrefill, 27);
    assert.equal(overview.data.phases.nDecode, 0);
    assert.equal(hasAbsolutePath(overview.data), false);

    const cards = await callTool(client, "list_cards", {});
    assert.equal(cards.data.cards.length, 1);
    assert.equal(cards.data.cards[0].dir, undefined);
    assert.equal(cards.data.cards[0].loaded, true);

    const hot = await callTool(client, "get_hot_ops", { scope: "file", topN: 5 });
    assert.equal(hot.result.isError, undefined, hot.text);
    assert.equal(hot.data.ops[0].name, "AivKernel");
    assert.equal(hot.data.ops[0].count, 729);
    assert.ok(Math.abs(hot.data.ops[0].durUs - 412702.33) < 0.02, `AivKernel durUs=${hot.data.ops[0].durUs}`);

    const search = await callTool(client, "search_ops", { q: "DispatchFFNCombine", scope: "file", topN: 10 });
    assert.equal(search.result.isError, undefined, search.text);
    assert.ok(search.data.ops.some((op) => op.name.includes("DispatchFFNCombine")));

    const breakdown = await callTool(client, "get_module_breakdown", {});
    assert.equal(breakdown.result.isError, undefined, breakdown.text);
    assert.ok(Array.isArray(breakdown.data.items) && breakdown.data.items.length > 0);
    assert.ok(JSON.stringify(breakdown.data).length < 30000, "模块拆分结果应受限额约束");

    const compare = await callTool(client, "compare_chunks", { a: 1, b: 2 });
    assert.equal(compare.result.isError, undefined, compare.text);
    assert.equal(compare.data.ok, true);

    const host = await callTool(client, "get_host_apis", { topN: 5 });
    assert.equal(host.result.isError, undefined, host.text);
    assert.equal(host.data.ok, true);
    assert.ok(Array.isArray(host.data.ops) && host.data.ops.length > 0);
    assert.ok(host.data.ops[0].durUs > 0);

    const hostSearch = await callTool(client, "search_host_apis", { q: "acl", topN: 5 });
    assert.equal(hostSearch.result.isError, undefined, hostSearch.text);
    assert.equal(hostSearch.data.ok, true);

    const badCard = await callTool(client, "get_hot_ops", { card: "不存在的卡" });
    assert.equal(badCard.result.isError, true);
    assert.equal(badCard.data.ok, false);
    assert.equal(badCard.data.error.code, "invalid_argument");
    assert.match(badCard.data.error.message, /没有这张卡/);
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("缺少 Profiling 的数据组返回可读缺失错误而不是内部异常", async () => {
  const root = await makeTempRoot();
  await fspWriteGroup(root, "empty", { name: "空组" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "empty" } });
  try {
    const r = await callTool(client, "get_overview", {});
    assert.equal(r.result.isError, true);
    assert.equal(r.data.error.code, "missing_data");
    assert.match(r.data.error.message, /未挂载 Profiling/);
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("run 多卡合成组：概览保留空的卡目录且不把空串写成未知错误", async () => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "run", "run");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "run" } });
  try {
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.ok, true);
    assert.equal(overview.data.form, "run");
    assert.equal(overview.data.model, "DeepSeek-V4-Flash");
    assert.equal(overview.data.layers, 43);
    assert.equal(overview.data.cards.length, 2);
    assert.equal(overview.data.cards.some((card) => card.dir === "未知错误"), false);
    assert.equal(overview.data.cards.every((card) => card.dir === ""), true);
    assert.equal(hasAbsolutePath(overview.data), false);

    const cards = await callTool(client, "list_cards", {});
    assert.equal(cards.result.isError, undefined, cards.text);
    assert.equal(cards.data.cards.length, 2);
    assert.equal(cards.data.cards[0].dir, undefined);
    assert.equal(cards.data.cards.every((card) => card.loaded), true);
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("双卡 Profiling：通信、卡对比、chunk 对比、算子实例、算子对齐与 Host 卡对比", fixtureOptions.profiling, async () => {
  const root = await makeTempRoot();
  await addMultiCardProfilingDir(root, "multi");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "multi" } });
  try {
    const cards = await callTool(client, "list_cards", {});
    assert.equal(cards.result.isError, undefined, cards.text);
    assert.equal(cards.data.cards.length, 2);
    assert.equal(cards.data.cards[1].rn, 1);
    assert.equal(cards.data.cards.every((card) => card.loaded), true);

    const comm = await callTool(client, "get_comm", { topN: 5 });
    assert.equal(comm.result.isError, undefined, comm.text);
    assert.equal(comm.data.nRows, 783);
    assert.ok(comm.data.ops.some((op) => op.name.startsWith("hcom_send")));

    const compare = await callTool(client, "compare_cards", { topN: 3 });
    assert.equal(compare.result.isError, undefined, compare.text);
    assert.equal(compare.data.n, 2);
    assert.equal(compare.data.cards[0].nRows, 29916);
    assert.equal(compare.data.cards[0].top[0].name, "AivKernel");
    assert.ok(Math.abs(compare.data.cards[0].commUs - 524934.146) < 0.1);

    const chunks = await callTool(client, "compare_card_chunks", {});
    assert.equal(chunks.result.isError, undefined, chunks.text);
    assert.equal(chunks.data.nCards, 2);
    assert.equal(chunks.data.nCompared, 27);
    assert.equal(chunks.data.nBalanced, 27);

    const instances = await callTool(client, "get_op_instances", { q: "AivKernel", limit: 3 });
    assert.equal(instances.result.isError, undefined, instances.text);
    assert.equal(instances.data.cards[0].n, 729);
    assert.equal(instances.data.cards[0].instances.length, 3);
    assert.equal(instances.data.cards[0].truncated, true);
    assert.equal(instances.data.cards[0].omitted, 726);

    const aligned = await callTool(client, "align_op", { q: "AivKernel" });
    assert.equal(aligned.result.isError, undefined, aligned.text);
    assert.equal(aligned.data.clocks.length, 2);
    assert.equal(aligned.data.names[0].counts[0].n, 729);
    assert.ok(aligned.data.names[0].nGroups > 0);

    const hostCompare = await callTool(client, "compare_host_apis", { q: "acl", topN: 3 });
    assert.equal(hostCompare.result.isError, undefined, hostCompare.text);
    assert.equal(hostCompare.data.n, 2);
    assert.ok(hostCompare.data.cards[0].top[0].name.includes("acl"));

    const tooMany = await callTool(client, "compare_cards", {
      cards: Array.from({ length: 9 }, (_, i) => `card-${i + 1}`),
    });
    assert.equal(tooMany.result.isError, true);
    assert.equal(tooMany.data.error.code, "invalid_argument");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

import fsp from "node:fs/promises";
import path from "node:path";
async function fspWriteGroup(root, group, manifest) {
  const dir = path.join(root, group);
  await fsp.mkdir(dir, { recursive: true });
  await fsp.writeFile(path.join(dir, "pae-group.json"), JSON.stringify(manifest), "utf8");
}
