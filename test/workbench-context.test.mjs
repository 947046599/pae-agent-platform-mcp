import test from "node:test";
import assert from "node:assert/strict";
import { callTool, connectServer, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { addWebLinkCsvGroup, makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";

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

test("后台显存页快照仍可用于读取当前参数和结果", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  assert.equal((await update(workbench.base_url, {
    tab_id: firstTab,
    sequence: 1,
    page: "kv-calculator",
    visible: false,
    activate: false,
    group: "w",
    page_state: {
      ready: true,
      params: { model: "Qwen3.5-27B", tp: 2, dp: 1, num_npus: 2 },
      result: { gib: { available_kv: 64.5 }, concurrency: { effective: 32 } },
    },
  })).status, 200);

  const current = await callTool(client, "get_memory_context");
  assert.equal(current.result.isError, undefined, current.text);
  assert.equal(current.data.source, "workbench");
  assert.equal(current.data.status, "background");
  assert.equal(current.data.params.tp, 2);
  assert.equal(current.data.result.gib.available_kv, 64.5);
  assert.ok(Number.isFinite(current.data.age_ms));
  assert.equal(current.data.stale, false);
  assert.match(current.data.updated_at, /^\d{4}-\d{2}-\d{2}T/);
});

test("显存上下文保留完整结果协议并过滤未知字段", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  assert.equal((await update(workbench.base_url, {
    tab_id: firstTab,
    sequence: 1,
    page: "kv-calculator",
    visible: true,
    activate: true,
    group: "w",
    page_state: {
      ready: true,
      params: { model: "Qwen3-32B", tp: 2, dp: 2, num_npus: 4 },
      result: {
        caliber: "estimate",
        feasibility: {
          physical_fit: true,
          startup_fit: true,
          headroom_gib: 4.5,
          required_blocks: 64,
          feasible: true,
          reasons: ["示例原因"],
        },
        warnings: ["示例警告"],
        assumptions: {
          model: "Qwen3-32B",
          quantization: "w8a8",
          device_type: "950DT",
          num_npus: 4,
          tp: 2,
          input_len: 8192,
          input_len_effective: 8192,
          output_len: 512,
          max_model_len: 32768,
          gpu_memory_utilization: 0.9,
          chat_template: "chat-thinking",
          chat_template_calibrated: true,
        },
        combo: { dp: 2, tp: 2, ep: 4, label: "DP2TP2" },
        gib: {
          npu_hbm: 96,
          os_reserved: 4.25,
          free_hbm: 91.75,
          vllm_budget: 82.575,
          weight_per_rank: 16,
          peak_activation: 0.5469,
          non_torch: 1.2441,
          npu_graph: 0.2515,
          budget_per_rank: 64.784,
          auto_budget: 64.784,
          available_kv: 64.784,
        },
        pool: {
          tokens: 530687,
          num_blocks: 4146,
          usable_blocks: 4145,
          block_size: 128,
          bytes_per_block: 16777216,
          kv_bytes_per_token: 262144,
          max_sequence_tokens: 32768,
        },
        concurrency: {
          effective: 120,
          effective_total: 120,
          effective_per_rank: 60,
          steady_end: 120,
          admission_wave1: 120,
          memory: 120,
          memory_total: 120,
          memory_per_rank: 60,
          max_num_seqs: 128,
          max_num_seqs_total: 128,
          max_num_seqs_per_rank: 64,
          blocks: {
            admission_required: 64,
            peak_held: 68,
            end_held: 68,
            start_held: 64,
            sawtooth_delta: 0,
          },
          prefill: { total: 128, per_rank: 64, admission_blocks: 64, resident_blocks: 64 },
          decode: { total: 120, per_rank: 60, peak_held_blocks: 68 },
          secret: "不得保留",
        },
        raw: "不得保留",
      },
    },
  })).status, 200);

  const current = await callTool(client, "get_memory_context");
  assert.equal(current.result.isError, undefined, current.text);
  assert.equal(current.data.result.caliber, "estimate");
  assert.equal(current.data.result.feasibility.feasible, true);
  assert.deepEqual(current.data.result.feasibility.reasons, ["示例原因"]);
  assert.deepEqual(current.data.result.warnings, ["示例警告"]);
  assert.equal(current.data.result.assumptions.model, "Qwen3-32B");
  assert.equal(current.data.result.combo.dp, 2);
  assert.equal(current.data.result.gib.free_hbm, 91.75);
  assert.equal(current.data.result.pool.num_blocks, 4146);
  assert.equal(current.data.result.pool.kv_bytes_per_token, 262144);
  assert.equal(current.data.result.concurrency.effective_total, 120);
  assert.equal(current.data.result.concurrency.effective_per_rank, 60);
  assert.equal(current.data.result.concurrency.memory_total, 120);
  assert.equal(current.data.result.concurrency.memory_per_rank, 60);
  assert.equal(current.data.result.concurrency.max_num_seqs_total, 128);
  assert.equal(current.data.result.concurrency.max_num_seqs_per_rank, 64);
  assert.equal(current.data.result.concurrency.blocks.admission_required, 64);
  assert.equal(current.data.result.concurrency.prefill.per_rank, 64);
  assert.equal(current.data.result.concurrency.decode.per_rank, 60);
  assert.equal(current.data.result.raw, undefined);
  assert.equal(current.data.result.concurrency.secret, undefined);
});

test("后台显存页快照与同一数据组上下文合并", async t => {
  const root = await makeTempRoot();
  await writeManifest(root, "w", {
    name: "组 w",
    memory: {
      model: "Qwen3.5-27B",
      tp: 4,
      dp: 1,
      num_npus: 4,
      gpu_memory_utilization: 0.85,
    },
  });
  await writeManifest(root, "other", {
    name: "组 other",
    memory: { model: "Qwen3.5-27B", tp: 8, dp: 1, num_npus: 8 },
  });
  const { client, transport } = await connectServer({
    env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "w" },
  });
  t.after(async () => {
    await transport.close();
    await removeTempRoot(root);
  });
  const { data: workbench } = await callTool(client, "get_workbench");
  assert.equal((await update(workbench.base_url, {
    tab_id: firstTab,
    sequence: 1,
    page: "kv-calculator",
    visible: false,
    activate: false,
    group: "w",
    page_state: {
      ready: true,
      params: { model: "Qwen3.5-27B", tp: 2, num_npus: 2 },
      result: { gib: { available_kv: 64.5 } },
    },
  })).status, 200);

  const current = await callTool(client, "get_memory_context");
  assert.equal(current.result.isError, undefined, current.text);
  assert.equal(current.data.source, "workbench+group");
  assert.equal(current.data.params.tp, 2);
  assert.equal(current.data.params.gpu_memory_utilization, 0.85);
  assert.equal(current.data.sources.tp, "workbench");
  assert.equal(current.data.sources.gpu_memory_utilization, "memory");
  assert.equal(current.data.workbench.status, "background");
  assert.equal(current.data.group_context.group, "w");

  const sameGroup = await callTool(client, "get_memory_context", { group: "w" });
  assert.equal(sameGroup.result.isError, undefined, sameGroup.text);
  assert.equal(sameGroup.data.source, "workbench+group");
  assert.equal(sameGroup.data.params.tp, 2);

  const otherGroup = await callTool(client, "get_memory_context", { group: "other" });
  assert.equal(otherGroup.result.isError, undefined, otherGroup.text);
  assert.equal(otherGroup.data.group, "other");
  assert.equal(otherGroup.data.params.tp, 8);
  assert.equal(otherGroup.data.workbench, undefined);
});

test("后台调度页和 Host 页快照仍可用于读取当前状态", async t => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  assert.equal((await update(workbench.base_url, {
    tab_id: firstTab,
    sequence: 1,
    page: "vllm-scheduler",
    visible: false,
    activate: true,
    group: "demo",
    page_state: {
      ready: true,
      params: { mnbt: 4096, mode: "closed" },
      result: { ttftMean: 0.205, tpotMean: 0.031, throughput: 336.6 },
    },
  })).status, 200);

  const scheduler = await callTool(client, "get_scheduler_context");
  assert.equal(scheduler.result.isError, undefined, scheduler.text);
  assert.equal(scheduler.data.source, "workbench");
  assert.equal(scheduler.data.status, "background");
  assert.equal(scheduler.data.metrics.ttftMean, 0.205);
  assert.ok(Number.isFinite(scheduler.data.age_ms));

  assert.equal((await update(workbench.base_url, {
    tab_id: otherTab,
    sequence: 1,
    page: "host-analysis",
    visible: false,
    activate: true,
    group: "host",
    page_state: {
      ready: true,
      params: { file: "trace.ftrace", format: "ftrace", thread: "python3", threadCount: 8 },
      result: { threadCount: 8, pidCount: 3, preemptUs: 10000, durationUs: 90000 },
    },
  })).status, 200);

  const host = await callTool(client, "get_host_context");
  assert.equal(host.result.isError, undefined, host.text);
  assert.equal(host.data.source, "workbench");
  assert.equal(host.data.status, "background");
  assert.equal(host.data.result.threadCount, 8);
  assert.equal(host.data.result.preemptUs, 10000);
  assert.ok(Number.isFinite(host.data.age_ms));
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
