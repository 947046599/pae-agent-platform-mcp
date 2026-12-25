import test from "node:test";
import assert from "node:assert/strict";
import { callTool, connectServer, TEST_HTTP_TOKEN } from "./helpers.mjs";

const tabId = "c".repeat(32);

async function update(url, snapshot) {
  const response = await fetch(url + "/context", {
    method: "POST",
    headers: { authorization: "Bearer " + TEST_HTTP_TOKEN, "content-type": "application/json" },
    body: JSON.stringify(snapshot),
  });
  return response.json();
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function schedulerSnapshot(sequence, extra = {}) {
  return {
    tab_id: tabId, sequence, page: "vllm-scheduler", visible: true, activate: true, group: "demo",
    page_state: { ready: true, params: { mnbt: 4096, mode: "closed" }, result: { throughput: 336.6, done: 48 } },
    ...extra,
  };
}

test("未配置网页联动时 apply_scheduler_params 直接写入独立工作台并带页面结果回执", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");

  const noPage = await callTool(client, "apply_scheduler_params", { mnbt: 8192 });
  assert.equal(noPage.result.isError, true);
  assert.equal(noPage.data.error.code, "workbench_not_open");

  await update(workbench.base_url, {
    tab_id: tabId, sequence: 1, page: "workbench", visible: true, activate: true, group: "demo",
    page_state: { ready: true },
  });
  const wrongPage = await callTool(client, "apply_scheduler_params", { mnbt: 8192 });
  assert.equal(wrongPage.data.error.code, "page_not_ready");

  await update(workbench.base_url, schedulerSnapshot(2));
  const pending = callTool(client, "apply_scheduler_params", { mnbt: 8192, mode: "rate", rate: 8, wait_ms: 4000 });

  let apply = null;
  for (let i = 0; i < 20 && !apply; i++) {
    apply = (await update(workbench.base_url, schedulerSnapshot(3 + i))).apply;
    if (!apply) await sleep(25);
  }
  assert.equal(apply.id, "apply-1");
  assert.equal(apply.page, "vllm-scheduler");
  assert.deepEqual(apply.params, { mnbt: 8192, mode: "rate", rate: 8 });

  await update(workbench.base_url, schedulerSnapshot(40, {
    applied: { id: apply.id, ok: true },
    page_state: {
      ready: true, params: { mnbt: 8192, mode: "rate", rate: 8 },
      result: { throughput: 469.6, done: 48, preempts: 0, ttftMean: 1.19, tpotMean: 0.0525, simDur: 8.48, outTok: 3984 },
    },
  }));
  const receipt = await pending;
  assert.notEqual(receipt.result.isError, true);
  assert.equal(receipt.data.applied, true);
  assert.equal(receipt.data.source, "workbench");
  assert.equal(receipt.data.group, "demo");
  assert.equal(receipt.data.applied_params.mnbt, 8192);
  assert.equal(receipt.data.done, 48);
  assert.equal(receipt.data.throughput.unit, "tok/s");
  assert.equal(receipt.data.throughput.value, 469.6);
  assert.equal(receipt.data.ttft.mean_s, 1.19);

  const mismatch = await callTool(client, "apply_scheduler_params", { mnbt: 8192, expected_group_id: "other" });
  assert.equal(mismatch.data.error.code, "group_mismatch");
});

test("工作台未回执时返回 timeout，页面报错时回传失败原因", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  await update(workbench.base_url, schedulerSnapshot(1));

  const timeout = await callTool(client, "apply_scheduler_params", { mns: 32, wait_ms: 150 });
  assert.notEqual(timeout.result.isError, true);
  assert.equal(timeout.data.ok, false);
  assert.equal(timeout.data.status, "timeout");

  const failing = callTool(client, "apply_scheduler_params", { mns: 64, wait_ms: 3000 });
  let apply = null;
  for (let i = 0; i < 20 && !apply; i++) {
    apply = (await update(workbench.base_url, schedulerSnapshot(2 + i))).apply;
    if (!apply) await sleep(25);
  }
    await update(workbench.base_url, schedulerSnapshot(40, { applied: { id: apply.id, ok: false, error: "该页面不支持应用参数" } }));
  const rejected = await failing;
  assert.notEqual(rejected.result.isError, true);
  assert.equal(rejected.data.ok, false);
  assert.equal(rejected.data.status, "rejected");
  assert.equal(rejected.data.message, "该页面不支持应用参数");
});

test("后台工作台快照不用于正式应用参数", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  await update(workbench.base_url, schedulerSnapshot(1, { visible: false, activate: false }));

  const rejected = await callTool(client, "apply_scheduler_params", { mnbt: 8192, wait_ms: 150 });
  assert.equal(rejected.result.isError, true);
  assert.equal(rejected.data.error.code, "workbench_background");
});

test("apply_memory_params 同样写入工作台显存页并返回页面 result", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  const snapshot = sequence => ({
    tab_id: tabId, sequence, page: "kv-calculator", visible: true, activate: true, group: null,
    page_state: { ready: true, params: { tp: 2 }, result: { gib: { available_kv: 60 } } },
  });
  await update(workbench.base_url, snapshot(1));
  const pending = callTool(client, "apply_memory_params", { tp: 4, wait_ms: 4000 });
  let apply = null;
  for (let i = 0; i < 20 && !apply; i++) {
    apply = (await update(workbench.base_url, snapshot(2 + i))).apply;
    if (!apply) await sleep(25);
  }
  assert.deepEqual(apply.params, { tp: 4 });
  await update(workbench.base_url, { ...snapshot(40), applied: { id: apply.id, ok: true },
    page_state: { ready: true, params: { tp: 4 }, result: { gib: { available_kv: 70.25 } } } });
  const receipt = await pending;
  assert.equal(receipt.data.applied, true);
  assert.equal(receipt.data.result.gib.available_kv, 70.25);
});
