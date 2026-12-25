import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import fsp from "node:fs/promises";
import path from "node:path";
import { connectServer, callTool, MCP_ROOT } from "./helpers.mjs";
import { COMMUNITY_STATE } from "./fixtures.mjs";
import { TOOLS } from "../src/tools/definitions.js";
import { createCommunityDailyStore, getCommunityDailyDashboard } from "../src/lib/community.js";

function numbersOf(data) {
  return (data.items || []).map((item) => item.number);
}

function jsonResponse(value, status = 200) {
  return new Response(JSON.stringify(value), {
    status,
    headers: { "content-type": "application/json" },
  });
}

async function startUpstream(handler) {
  const server = http.createServer(handler);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${server.address().port}/state.json`,
    close: () => new Promise((resolve) => {
      server.closeAllConnections?.();
      server.close(resolve);
    }),
  };
}

test("社区日报直接读取上游：模型、特性、分类、时间窗与含糊名口径保持不变", async () => {
  let reads = 0;
  const upstream = await startUpstream((req, res) => {
    reads += 1;
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify(COMMUNITY_STATE));
  });
  const { client, transport } = await connectServer({
    env: { PAE_MCP_COMMUNITY_STATE_URL: upstream.url },
  });
  try {
    const byModel = await callTool(client, "search_community_prs", { model: "GLM5.2" });
    assert.equal(byModel.result.isError, undefined, byModel.text);
    assert.equal(byModel.data.source, "community_daily");
    assert.equal(byModel.data.cache.hit, false);
    assert.equal(byModel.data.cache.stale, false);
    assert.deepEqual(numbersOf(byModel.data), [20, 10]);
    assert.equal(reads, 1);

    const byFeature = await callTool(client, "search_community_prs", { feature: "mtp" });
    assert.equal(byFeature.result.isError, undefined, byFeature.text);
    assert.equal(byFeature.data.cache.hit, true);
    assert.deepEqual(numbersOf(byFeature.data), [10]);
    assert.equal(reads, 1, "缓存有效期内不应重复访问上游");

    const ambiguous = await callTool(client, "search_community_prs", { model: "GLM" });
    assert.equal(ambiguous.data.ambiguous, true);
    assert.deepEqual(ambiguous.data.candidates.map((item) => item.id).sort(), ["glm-5.2", "glm51"]);

    const perf = await callTool(client, "search_community_prs", {
      model: "GLM5.2", category: "性能",
    });
    assert.deepEqual(numbersOf(perf.data), [20]);
    assert.deepEqual(perf.data.relatedFeatures.map((item) => item.number), [10]);

    const window = await callTool(client, "search_community_prs", { feature: "mtp", days: 1 });
    assert.equal(window.data.window.start, "2026-10-23");
    assert.deepEqual(numbersOf(window.data), [10]);

    const missing = await callTool(client, "search_community_prs", {});
    assert.equal(missing.result.isError, true);
    assert.equal(missing.data.error.code, "invalid_argument");

    const removedGroup = await callTool(client, "search_community_prs", {
      group: "community", model: "GLM5.2",
    });
    assert.equal(removedGroup.result.isError, true);
    assert.equal(removedGroup.data.error.code, "invalid_argument");
    assert.match(removedGroup.text, /不支持的参数/);

    const refreshed = await callTool(client, "refresh_community_daily", {});
    assert.equal(refreshed.result.isError, undefined, refreshed.text);
    assert.equal(refreshed.data.cache.limited, true, "30 秒内重复刷新应复用缓存");
    assert.equal(reads, 1);
  } finally {
    await transport.close();
    await upstream.close();
  }
});

test("社区日报更新策略：10 分钟缓存、30 秒刷新保护、镜像回退与旧缓存兜底", async () => {
  let now = 0;
  let calls = 0;
  let shouldFail = false;
  let generation = 0;
  const store = createCommunityDailyStore({
    urls: ["https://mirror-one.invalid/state.json", "https://mirror-two.invalid/state.json"],
    now: () => now,
    ttlMs: 1_000,
    minRefreshMs: 100,
    fetchImpl: async (url) => {
      calls += 1;
      if (shouldFail) throw new TypeError("network unavailable");
      if (url.includes("mirror-one")) throw new TypeError("first mirror unavailable");
      generation += 1;
      return jsonResponse({ ...COMMUNITY_STATE, generatedAt: `2026-10-${20 + generation}T00:00:00Z` });
    },
  });

  const first = await store.load();
  assert.equal(first.metadata.hit, false);
  assert.equal(first.metadata.mirror, 2);
  assert.equal(calls, 2, "第一个镜像失败后应继续读取下一个镜像");

  const cached = await store.load();
  assert.equal(cached.metadata.hit, true);
  assert.equal(calls, 2);

  now = 1_001;
  const expired = await store.load();
  assert.equal(expired.metadata.hit, false);
  assert.equal(calls, 4);

  now += 10;
  const limited = await store.load({ refresh: true });
  assert.equal(limited.metadata.limited, true);
  assert.equal(calls, 4);

  now += 90;
  const refreshed = await store.load({ refresh: true });
  assert.equal(refreshed.metadata.limited, false);
  assert.equal(calls, 6);

  now += 1_001;
  shouldFail = true;
  const stale = await store.load();
  assert.equal(stale.metadata.stale, true);
  assert.equal(stale.metadata.hit, true);
  assert.match(stale.metadata.warning, /最近一次成功读取/);
  assert.equal(stale.state.generatedAt, refreshed.state.generatedAt);
});

test("社区日报首次读取失败和响应超限时返回可读错误", async () => {
  const store = createCommunityDailyStore({
    urls: ["https://state.invalid/state.json"],
    maxBytes: 32,
    fetchImpl: async () => new Response(JSON.stringify(COMMUNITY_STATE)),
  });
  await assert.rejects(
    () => store.load(),
    (error) => error.code === "community_unreachable" && /大小上限/.test(error.message),
  );

  const offline = createCommunityDailyStore({
    urls: ["https://state.invalid/state.json"],
    fetchImpl: async () => { throw new TypeError("offline"); },
  });
  await assert.rejects(
    () => offline.load(),
    (error) => error.code === "community_unreachable" && /暂时无法读取/.test(error.message),
  );
});

test("工作台和工具注册不再暴露社区快照数据源", async () => {
  const html = await fsp.readFile(path.join(MCP_ROOT, "runtime", "workbench", "index.html"), "utf8");
  assert.doesNotMatch(html, /社区快照|community:\[|slot==="community"/);
  assert.match(html, /社区日报/);

  const manage = TOOLS.find((tool) => tool.name === "manage_workbench");
  assert.equal(manage.inputSchema.properties.slot.enum.includes("community"), false);

  const search = TOOLS.find((tool) => tool.name === "search_community_prs");
  assert.equal(Object.hasOwn(search.inputSchema.properties, "group"), false);
  assert.ok(TOOLS.some((tool) => tool.name === "refresh_community_daily"));
});

test("社区日报工作台数据包含模型列表、近 30 天 PR 和社区统计", async () => {
  const store = createCommunityDailyStore({
    urls: ["https://state.invalid/state.json"],
    fetchImpl: async () => jsonResponse(COMMUNITY_STATE),
  });
  const data = await getCommunityDailyDashboard({ store });
  assert.equal(data.ok, true);
  assert.equal(data.source, "community_daily");
  assert.equal(data.day, "2026-10-23");
  assert.deepEqual(data.models.map((model) => model.id).sort(), ["glm-5.2", "glm51", "qwen3.5"]);
  assert.deepEqual(data.prs.map((item) => item.number), [20, 10, 11, 12]);
  assert.equal(data.prs.find((item) => item.number === 10).categoryName, "功能");
  assert.ok(data.prs.find((item) => item.number === 10).features.some((item) => item.id === "mtp"));
  assert.equal(data.stats.models, 3);
  assert.equal(data.stats.recentPrs, 4);
  assert.equal(data.stats.todayUpdates, 3);
});
