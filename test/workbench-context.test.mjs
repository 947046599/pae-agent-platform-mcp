import test from "node:test";
import assert from "node:assert/strict";
import { callTool, connectServer, TEST_HTTP_TOKEN } from "./helpers.mjs";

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
