import test from "node:test";
import assert from "node:assert/strict";
import { callTool, connectServer, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { addWebLinkCsvGroup, makeTempRoot, removeTempRoot } from "./fixtures.mjs";

const firstTab = "a".repeat(32);
const otherTab = "b".repeat(32);

async function update(url, snapshot, token = TEST_HTTP_TOKEN) {
  return fetch(url + "/context", {
    method: "POST",
    headers: { authorization: "Bearer " + token, "content-type": "application/json" },
    body: JSON.stringify(snapshot),
  });
}

test("MCP 读取最新显存页参数，丢弃乱序更新和非白名单内容", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  const snapshot = {
    tab_id: firstTab, sequence: 1, page: "kv-calculator", visible: true, activate: true,
    group: null, page_state: {
      ready: true,
      params: { tp: 2, dp: 1, num_npus: 2, secret: "隐藏测试字段" },
      result: { gib: { available_kv: 63.77 }, raw: "原始文件不应进入上下文" },
    },
  };
  assert.equal((await update(workbench.base_url, snapshot, "invalid")).status, 401);
  assert.equal((await update(workbench.base_url, snapshot)).status, 200);
  const first = await callTool(client, "get_workbench_context");
  assert.equal(first.data.page.id, "kv-calculator");
  assert.equal(first.data.page_state.params.tp, 2);
  assert.equal(first.data.page_state.params.secret, undefined);
  assert.equal(first.data.page_state.result.raw, undefined);

  const changed = {
    ...snapshot, sequence: 2, activate: false,
    page_state: { ready: true, params: { tp: 4, dp: 1, num_npus: 4 }, result: { gib: { available_kv: 70.25 } } },
  };
  assert.equal((await update(workbench.base_url, changed)).status, 200);
  await update(workbench.base_url, snapshot);
  const current = await callTool(client, "get_memory_context");
  assert.equal(current.data.source, "workbench");
  assert.equal(current.data.params.num_npus, 4);
  assert.equal(current.data.result.gib.available_kv, 70.25);

  const pending = { ...changed, sequence: 3, page_state: { ...changed.page_state, ready: false } };
  await update(workbench.base_url, pending);
  const loading = await callTool(client, "get_memory_context");
  assert.equal(loading.data.ready, false);
  assert.equal(loading.data.result, null);

  await update(workbench.base_url, {
    tab_id: otherTab, sequence: 1, page: "vllm-scheduler", visible: true, activate: true,
    group: null, page_state: { ready: true, params: { mnbt: 2048 }, result: { ttftMean: 0.205 } },
  });
  await update(workbench.base_url, { ...changed, sequence: 4 });
  const selected = await callTool(client, "get_workbench_context");
  assert.equal(selected.data.page.id, "vllm-scheduler");
  const scheduler = await callTool(client, "get_scheduler_context");
  assert.equal(scheduler.data.metrics.ttftMean, 0.205);

  const explicit = await callTool(client, "get_workbench_context", { tab_id: firstTab });
  assert.equal(explicit.data.page.id, "kv-calculator");
  await update(workbench.base_url, { tab_id: otherTab, sequence: 2, closed: true });
  const replay = await update(workbench.base_url, { ...snapshot, tab_id: otherTab });
  assert.equal((await replay.json()).accepted, false);
  const closed = await callTool(client, "get_workbench_context", { tab_id: otherTab });
  assert.equal(closed.data.status, "unavailable");
});

test("独立工作台负载分析选择自动注入 Profiling 工具，显式参数仍优先", async t => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "run", "run");
  const { client, transport } = await connectServer({
    env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "run" },
  });
  t.after(async () => {
    await transport.close();
    await removeTempRoot(root);
  });

  const overview = await callTool(client, "get_overview", {});
  assert.equal(overview.result.isError, undefined, overview.text);
  const pp0 = overview.data.cards.find(card => card.pp === 0);
  const pp1 = overview.data.cards.find(card => card.pp === 1);
  assert.ok(pp0 && pp1);

  const whole = await callTool(client, "get_hot_ops", { scope: "file", topN: 10 });
  assert.equal(whole.result.isError, undefined, whole.text);
  const { data: workbench } = await callTool(client, "get_workbench");
  const snapshot = {
    tab_id: firstTab,
    sequence: 1,
    page: "workload-analysis",
    visible: true,
    activate: true,
    group: "run",
    page_state: {
      ready: true,
      params: {
        dataset: "run",
        model: overview.data.model,
        form: "run",
        rank: "tp0·ep0·rank0",
        cards: overview.data.cards.length,
        kind: "pass",
        passIdx: 0,
        chunkK: 1,
        stage: 0,
        scope: "pp0 · Prefill 1",
        t0: 3900,
        t1: 92635,
      },
      result: { rows: 88, totalUs: 440 },
    },
  };
  assert.equal((await update(workbench.base_url, snapshot)).status, 200);
  const selected = await callTool(client, "get_hot_ops", { topN: 10 });
  assert.equal(selected.result.isError, undefined, selected.text);
  assert.equal(selected.data.group, "run");
  assert.equal(selected.data.cardKey, pp0.key);
  assert.equal(selected.data.scope, "pp0 · Prefill 1");
  assert.ok(selected.data.nRows < whole.data.nRows);
  assert.notEqual(selected.data.totalDur, whole.data.totalDur);

  const sameGroup = await callTool(client, "get_hot_ops", { group: "run", topN: 10 });
  assert.equal(sameGroup.result.isError, undefined, sameGroup.text);
  assert.equal(sameGroup.data.cardKey, pp0.key);
  assert.equal(sameGroup.data.scope, "pp0 · Prefill 1");

  const explicitScope = await callTool(client, "get_hot_ops", { scope: "file", topN: 10 });
  assert.equal(explicitScope.result.isError, undefined, explicitScope.text);
  assert.equal(explicitScope.data.scope, "整份文件");
  assert.equal(explicitScope.data.nRows, whole.data.nRows);

  const explicitCard = await callTool(client, "get_hot_ops", { card: pp1.key, topN: 10 });
  assert.equal(explicitCard.result.isError, undefined, explicitCard.text);
  assert.equal(explicitCard.data.cardKey, pp1.key);
  assert.equal(explicitCard.data.scope, pp1.label);

  snapshot.sequence = 2;
  snapshot.page_state.params = {
    ...snapshot.page_state.params,
    stage: 1,
    scope: "pp1 · Prefill 1",
    cardKey: pp1.key,
  };
  assert.equal((await update(workbench.base_url, snapshot)).status, 200);
  const context = await callTool(client, "get_workbench_context", {});
  assert.equal(context.data.page_state.params.cardKey, pp1.key);
  const exactCard = await callTool(client, "get_hot_ops", { topN: 10 });
  assert.equal(exactCard.result.isError, undefined, exactCard.text);
  assert.equal(exactCard.data.cardKey, pp1.key);
  assert.equal(exactCard.data.scope, "pp1 · Prefill 1");
});
