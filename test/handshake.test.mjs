import test from "node:test";
import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import { connectServer, callTool, assertNoAbsolutePath } from "./helpers.mjs";

test("MCP 包只提供云端网关与本地 Agent 入口", async () => {
  const pkg = JSON.parse(await readFile(new URL("../package.json", import.meta.url), "utf8"));
  assert.equal(pkg.scripts.start, "node bin/pae-gateway.js");
  assert.deepEqual(Object.keys(pkg.bin).sort(), ["pae-agent", "pae-gateway"]);
  await assert.rejects(access(new URL("../bin/pae-mcp-http.js", import.meta.url)), { code: "ENOENT" });
});

test("HTTP 客户端可握手、发现工具并完成显存估算", async () => {
  const { client, transport } = await connectServer();
  try {
    const listed = await client.listTools();
    const names = listed.tools.map((t) => t.name);
    for (const name of ["estimate_memory", "get_memory_context", "get_overview", "simulate_scheduler", "get_host_context", "search_community_prs"]) {
      assert.ok(names.includes(name), `缺少工具 ${name}`);
    }
    const r = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", quantization: "bf16", device_type: "A2", num_npus: 4,
      input_len: 8192, output_len: 1024, tp: 2, dp: 2,
      max_model_len: 32768, max_num_seqs: 32, max_num_batched_tokens: 8192,
      block_size: 128, num_speculative_tokens: 0, chat_template: "none",
      checkpoint_weight_gb_per_npu: 16,
    });
    assert.equal(r.result.isError, undefined, r.text);
    assert.equal(r.data.ok, true);
    assert.equal(r.data.concurrency.max_num_seqs_per_rank, 32);
    assert.equal(r.data.concurrency.max_num_seqs, 64);
    assert.ok(Number.isFinite(r.data.concurrency.effective) && r.data.concurrency.effective > 0);
    assertNoAbsolutePath(r.data, "estimate_memory");
  } finally {
    await transport.close();
  }
});

test("没有数据根时显存上下文给出缺失说明而非崩溃", async () => {
  const { client, transport } = await connectServer();
  try {
    const r = await callTool(client, "get_memory_context", {});
    assert.equal(r.result.isError, true);
    assert.equal(r.data.ok, false);
    assert.match(r.text, /未配置|数据组|缺少/);
  } finally {
    await transport.close();
  }
});
