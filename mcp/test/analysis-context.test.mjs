import test from "node:test";
import assert from "node:assert/strict";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { callTool as executeTool, createServer } from "../src/server.js";
import { updateWorkbenchContext } from "../src/lib/workbench-context.js";

async function connectInProcess() {
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const server = createServer("http://127.0.0.1:8790/workbench");
  await server.connect(serverTransport);
  const client = new Client({ name: "pae-analysis-context-test", version: "1.0.0" });
  await client.connect(clientTransport);
  return {
    client,
    async close() {
      await client.close();
      await server.close();
    },
  };
}

test("激活 Skill 时自动返回当前工作台分析上下文", async t => {
  const connection = await connectInProcess();
  t.after(() => connection.close());
  updateWorkbenchContext({
    tab_id: "a".repeat(32),
    sequence: 1,
    page: "kv-calculator",
    visible: false,
    activate: false,
    group: "w",
    page_state: {
      ready: true,
      params: { model: "Qwen3-32B", tp: 2, dp: 1, num_npus: 2 },
      result: {
        caliber: "estimate",
        concurrency: { effective_total: 61, effective_per_rank: 61 },
      },
    },
  });

  const activated = await connection.client.callTool({
    name: "activate_skill",
    arguments: { id: "kv-calculator" },
  });
  assert.notEqual(activated.isError, true);
  const context = activated.structuredContent.analysis_context;
  assert.match(context.context_version, /^[a-f0-9]{16}$/);
  assert.equal(context.status, "background");
  assert.equal(context.group.id, "w");
  assert.equal(context.page.id, "kv-calculator");
  assert.equal(context.page_context.params.model, "Qwen3-32B");
  assert.deepEqual(context.skills.active, ["kv-calculator"]);
  assert.ok(context.skills.available.some((item) => item.id === "kv-calculator"));
  assert.deepEqual(context.skills.recommended, ["kv-calculator"]);
});

test("get_analysis_context 刷新当前页面且上下文版本随页面变化", async t => {
  const connection = await connectInProcess();
  t.after(() => connection.close());
  const tabId = "b".repeat(32);
  updateWorkbenchContext({
    tab_id: tabId,
    sequence: 1,
    page: "kv-calculator",
    visible: false,
    activate: false,
    group: "w",
    page_state: { ready: true, params: { model: "Qwen3-32B", tp: 2 } },
  });
  const activated = await connection.client.callTool({
    name: "activate_skill",
    arguments: { id: "kv-calculator" },
  });
  const firstVersion = activated.structuredContent.analysis_context.context_version;

  updateWorkbenchContext({
    tab_id: tabId,
    sequence: 2,
    page: "vllm-scheduler",
    visible: true,
    activate: true,
    group: "w",
    page_state: {
      ready: true,
      params: { mnbt: 4096, mode: "closed" },
      result: { ttftMean: 0.205 },
    },
  });
  const refreshed = await connection.client.callTool({ name: "get_analysis_context", arguments: {} });
  assert.notEqual(refreshed.isError, true);
  assert.equal(refreshed.structuredContent.page.id, "vllm-scheduler");
  assert.equal(refreshed.structuredContent.page_context.params.mnbt, 4096);
  assert.deepEqual(refreshed.structuredContent.skills.active, ["kv-calculator"]);
  assert.notEqual(refreshed.structuredContent.context_version, firstVersion);
});

test("领域工具在上下文变化后附带新上下文，未变化时只附轻量版本", async t => {
  const connection = await connectInProcess();
  t.after(() => connection.close());
  const tabId = "c".repeat(32);
  updateWorkbenchContext({
    tab_id: tabId,
    sequence: 1,
    page: "kv-calculator",
    visible: true,
    activate: true,
    group: "w",
    page_state: { ready: true, params: { model: "Qwen3-32B", tp: 2 } },
  });
  await connection.client.callTool({ name: "activate_skill", arguments: { id: "kv-calculator" } });
  updateWorkbenchContext({
    tab_id: tabId,
    sequence: 2,
    page: "vllm-scheduler",
    visible: true,
    activate: true,
    group: "w",
    page_state: { ready: true, params: { mnbt: 4096, mode: "closed" }, result: { ttftMean: 0.205 } },
  });

  const args = {
    model: "Qwen3-32B",
    tp: 2,
    num_npus: 2,
    checkpoint_weight_gb_per_npu: 16,
  };
  const changed = await connection.client.callTool({ name: "estimate_memory", arguments: args });
  assert.notEqual(changed.isError, true);
  assert.equal(changed.structuredContent.analysis_context.page.id, "vllm-scheduler");
  const version = changed.structuredContent.analysis_context.context_version;

  const unchanged = await connection.client.callTool({ name: "estimate_memory", arguments: args });
  assert.notEqual(unchanged.isError, true);
  assert.equal(unchanged.structuredContent.analysis_context, undefined);
  assert.equal(unchanged.structuredContent.context_meta.context_version, version);
  assert.equal(unchanged.structuredContent.context_meta.status, "live");
});

test("estimate_memory 未显式传参时自动使用当前显存页上下文", async t => {
  const connection = await connectInProcess();
  t.after(() => connection.close());
  updateWorkbenchContext({
    tab_id: "d".repeat(32),
    sequence: 1,
    page: "kv-calculator",
    visible: true,
    activate: true,
    group: "w",
    page_state: {
      ready: true,
      params: {
        model: "Qwen3-32B",
        quantization: "w8a8",
        device_type: "950DT",
        tp: 2,
        dp: 1,
        num_npus: 2,
      },
      result: { gib: { weight_per_rank: 16 } },
    },
  });
  await connection.client.callTool({ name: "activate_skill", arguments: { id: "kv-calculator" } });
  const estimated = await connection.client.callTool({ name: "estimate_memory", arguments: {} });
  assert.notEqual(estimated.isError, true);
  assert.equal(estimated.structuredContent.model, "Qwen3-32B");
  assert.equal(estimated.structuredContent.input.serving.tp, 2);
  assert.equal(estimated.structuredContent.prefill.source, "workbench");

  const overridden = await connection.client.callTool({
    name: "estimate_memory",
    arguments: { tp: 4, num_npus: 4 },
  });
  assert.notEqual(overridden.isError, true);
  assert.equal(overridden.structuredContent.input.serving.tp, 4);
});

test("分析上下文不可用时不影响 Skill 激活并明确标记 unavailable", async t => {
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const server = createServer("http://127.0.0.1:8790/workbench", {
    executeTool: async (name, args) => {
      if (name === "get_analysis_context") {
        return {
          isError: true,
          result: { ok: false, error: { code: "bridge_offline", message: "本地数据桥不在线" } },
        };
      }
      return executeTool(name, args);
    },
  });
  await server.connect(serverTransport);
  const client = new Client({ name: "pae-context-offline-test", version: "1.0.0" });
  await client.connect(clientTransport);
  t.after(async () => {
    await client.close();
    await server.close();
  });

  const activated = await client.callTool({ name: "activate_skill", arguments: { id: "kv-calculator" } });
  assert.notEqual(activated.isError, true);
  assert.equal(activated.structuredContent.analysis_context.ok, false);
  assert.equal(activated.structuredContent.analysis_context.status, "unavailable");
  assert.deepEqual(activated.structuredContent.active_skills, ["kv-calculator"]);
});
