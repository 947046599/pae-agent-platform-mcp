import test from "node:test";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";

test("独立显存页按 950DT 容量计算并支持离线重算", async (t) => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const args = { model: "deepseek-v4-flash", device_type: "950DT", hbm_gib: 96, checkpoint_weight_gb_per_npu: 30 };
  const { result, data: estimate } = await callTool(client, "get_memory_calculator", args);
  assert.equal(result.isError, undefined, JSON.stringify(estimate));
  assert.equal(estimate.gib.npu_hbm, 96);
  assert.ok(estimate.pool.tokens > 0);
  const { contents: [page] } = await client.readResource({ uri: estimate.artifact.uri });
  assert.equal(page.mimeType, "text/html");
  assert.match(page.text, /evaluateFromConfig/);
  const smaller = await callTool(client, "get_memory_calculator", { ...args, hbm_gib: 80 });
  assert.ok(smaller.data.gib.available_kv < estimate.gib.available_kv);
});

test("完整显存工作台内置平台表单、分片、KV 公式和并发视图", async (t) => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const args = { model: "DeepSeek-V4-Flash-0731", device_type: "950DT", hbm_gib: 96,
    checkpoint_weight_gb_per_npu: 39.599, aclgraph_count: 5, cann_gb: 1,
    enable_dsa_cp: true, kv_cache_dtype: "auto", num_speculative_tokens: 7 };
  const { data: estimate } = await callTool(client, "get_memory_calculator", args);
  assert.equal(estimate.ok, true);
  assert.equal(estimate.input.chat_template, "chat-thinking");
  assert.equal(estimate.input.serving.max_model_len, 1048576);
  assert.equal(estimate.concurrency.prefill.total, 305);
  assert.equal(estimate.concurrency.decode.total, 315);
  const { contents: [page] } = await client.readResource({ uri: estimate.artifact.uri });
  for (const id of ["family-select", "model-select", "weight-select", "weight-split", "kv-memory", "concurrency"]) {
    assert.ok(page.text.includes('id="' + id + '"'), id);
  }
  assert.ok(!/<script src=|<link rel="stylesheet"/.test(page.text));
});

test("独立页保留显式批宽并拒绝不匹配的仓库", async (t) => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());
  const args = { model: "DeepSeek-V4-Flash", device_type: "950DT", max_num_seqs: 32,
    checkpoint_weight_gb_per_npu: 30 };
  const { data: estimate } = await callTool(client, "get_memory_calculator", args);
  assert.equal(estimate.concurrency.max_num_seqs, 32);
  const { contents: [page] } = await client.readResource({ uri: estimate.artifact.uri });
  assert.ok(page.text.includes("state.calculatorMaxSeqs"));
  const invalid = await callTool(client, "get_memory_calculator", { ...args, weight_repo: "unknown/repo" });
  assert.equal(invalid.data.error.code, "weight_unavailable");
});
