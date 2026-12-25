import test from "node:test";
import assert from "node:assert/strict";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { connectServer } from "./helpers.mjs";
import { callTool as executeTool, createServer } from "../src/server.js";

function estimateArgs() {
  return {
    model: "Qwen3-32B",
    tp: 2,
    num_npus: 2,
    checkpoint_weight_gb_per_npu: 16,
  };
}

test("未激活领域 Skill 时 MCP 拒绝执行显存工具", async t => {
  const { client, transport } = await connectServer({ autoActivateSkills: false });
  t.after(() => transport.close());
  const blocked = await client.callTool({ name: "estimate_memory", arguments: estimateArgs() });
  assert.equal(blocked.isError, true);
  assert.equal(blocked.structuredContent.error.code, "skill_not_activated");
  assert.equal(blocked.structuredContent.error.details.required_skill, "kv-calculator");
  assert.deepEqual(blocked.structuredContent.error.details.next, {
    tool: "activate_skill",
    arguments: { id: "kv-calculator" },
  });
});

test("激活 Skill 后同一会话可调用对应领域工具", async t => {
  const { client, transport } = await connectServer({ autoActivateSkills: false });
  t.after(() => transport.close());
  const activated = await client.callTool({ name: "activate_skill", arguments: { id: "kv-calculator" } });
  assert.notEqual(activated.isError, true);
  assert.deepEqual(activated.structuredContent.active_skills, ["kv-calculator"]);

  const allowed = await client.callTool({ name: "estimate_memory", arguments: estimateArgs() });
  assert.notEqual(allowed.isError, true);
  assert.equal(allowed.structuredContent.ok, true);
  const listed = await client.callTool({ name: "list_skills", arguments: {} });
  assert.deepEqual(listed.structuredContent.active_skills, ["kv-calculator"]);
});

test("其他 Skill 的激活状态不能解锁当前领域工具", async t => {
  const { client, transport } = await connectServer({ autoActivateSkills: false });
  t.after(() => transport.close());
  await client.callTool({ name: "activate_skill", arguments: { id: "vllm-scheduler" } });
  const blocked = await client.callTool({ name: "estimate_memory", arguments: estimateArgs() });
  assert.equal(blocked.isError, true);
  assert.equal(blocked.structuredContent.error.code, "skill_not_activated");
  assert.equal(blocked.structuredContent.error.details.required_skill, "kv-calculator");
  assert.deepEqual(blocked.structuredContent.error.details.active_skills, ["vllm-scheduler"]);
});

test("读取 Skill 参考文件前也必须激活对应 Skill", async t => {
  const { client, transport } = await connectServer({ autoActivateSkills: false });
  t.after(() => transport.close());
  const blocked = await client.callTool({
    name: "read_skill_file",
    arguments: { id: "profiling-query", path: "references/query.md" },
  });
  assert.equal(blocked.isError, true);
  assert.equal(blocked.structuredContent.error.code, "skill_not_activated");
  assert.equal(blocked.structuredContent.error.details.required_skill, "profiling-query");

  await client.callTool({ name: "activate_skill", arguments: { id: "profiling-query" } });
  const allowed = await client.callTool({
    name: "read_skill_file",
    arguments: { id: "profiling-query", path: "references/query.md" },
  });
  assert.notEqual(allowed.isError, true);
});

async function connectIsolatedSession() {
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const server = createServer("http://127.0.0.1:8790/workbench", {
    executeTool: async (name, args) => {
      if (name === "estimate_memory") return { isError: false, result: { ok: true } };
      return executeTool(name, args);
    },
  });
  await server.connect(serverTransport);
  const client = new Client({ name: "pae-skill-isolation-test", version: "1.0.0" });
  await client.connect(clientTransport);
  return {
    client,
    async close() {
      await client.close();
      await server.close();
    },
  };
}

test("两个 MCP 会话的 Skill 激活状态互不影响", async t => {
  const first = await connectIsolatedSession();
  const second = await connectIsolatedSession();
  t.after(async () => {
    await first.close();
    await second.close();
  });

  await first.client.callTool({ name: "activate_skill", arguments: { id: "kv-calculator" } });
  const firstResult = await first.client.callTool({ name: "estimate_memory", arguments: {} });
  assert.notEqual(firstResult.isError, true);

  const secondResult = await second.client.callTool({ name: "estimate_memory", arguments: {} });
  assert.equal(secondResult.isError, true);
  assert.equal(secondResult.structuredContent.error.code, "skill_not_activated");
  const secondSkills = await second.client.callTool({ name: "list_skills", arguments: {} });
  assert.deepEqual(secondSkills.structuredContent.active_skills, []);
});
