import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { slim } = require("../runtime/query/kv_calculator.js");

function pageContextFunction(source) {
  const start = source.indexOf("global.paePageContext =");
  assert.ok(start >= 0, "显存页应包含 paePageContext");
  const arrow = source.indexOf("() =>", start);
  const open = source.indexOf("{", arrow);
  let depth = 0;
  for (let index = open; index < source.length; index++) {
    if (source[index] === "{") depth++;
    if (source[index] === "}" && --depth === 0) return source.slice(arrow, index + 1);
  }
  throw new Error("paePageContext 未闭合");
}

test("显存页面快照使用统一结果构建器并返回总有效并发", async () => {
  const source = await readFile(fileURLToPath(new URL("../runtime/kv-calculator/js/app.js", import.meta.url)), "utf8");
  const fn = new Function("global", "el", "D", "numFromForm", "state", "rafPending", "buildEffInput",
    `return (${pageContextFunction(source)});`);
  const state = {
    currentModel: { name: "Qwen3-32B" },
    evaluatedQuantization: "w8a8",
    calculatorMaxSeqs: 128,
    enableDsaCp: true,
    weightStatus: "ready",
    error: null,
    result: {
      input_len: 8192,
      npu_hbm_gb: 96,
      max_num_seqs: 128,
      kv_bytes_per_token: 262144,
      combinations: [{
        dp: 2,
        tp: 2,
        ep: 4,
        label: "DP2TP2",
        block_size: 128,
        bytes_per_block: 16777216,
        os_reserved_gb: 4.25,
        weight_per_npu_gb: 16,
        peak_activation_gb: 0.5,
        non_torch_gb: 1.2,
        npu_graph_gb: 0.2,
        budget_per_npu_gb: 64,
        available_kv_gb: 64,
        num_blocks: 4146,
        kv_cache_size: 530687,
        single_max_tokens: 32768,
        runtime_meta: {
          mns_per_rank: 64,
          blocks_fit_per_rank: 60,
          warnings: [],
        },
        effective_concurrency: {
          sweep: [{ effective_concurrency: 120, raw_concurrency: 120 }],
        },
        pd_concurrency: {
          prefill: { total_concurrency: 128, blocks_fit_per_rank: 64 },
          decode: { total_concurrency: 120, blocks_fit_per_rank: 60 },
        },
      }],
    },
  };
  const values = {
    tp: 2,
    dp: 2,
    ep: 4,
    npu_hbm_gb: 96,
    input_len: 8192,
    output_len: 512,
  };
  const context = fn(
    { KVC: { resultSnapshot: slim } },
    id => ({ value: id === "f-device_type" ? "950DT" : id === "weight-select" ? "Eco-Tech/Qwen3-32B" : "" }),
    { normalizeDeviceFamily: () => "A5", diesPerCard: () => 1 },
    key => values[key] ?? null,
    state,
    false,
    () => ({
      model: "Qwen3-32B",
      quantization: "w8a8",
      device_type: "950DT",
      num_npus: 2,
      input_len: 8192,
      output_len: 512,
      chat_template: "chat-thinking",
      serving: {
        tp: 2,
        dp: 2,
        max_model_len: 32768,
        max_num_seqs: 128,
        gpu_memory_utilization: 0.9,
      },
    }),
  )();

  assert.equal(context.ready, true);
  assert.equal(context.result.concurrency.effective, 120);
  assert.equal(context.result.concurrency.effective_total, 120);
  assert.equal(context.result.concurrency.effective_per_rank, 60);
  assert.equal(context.result.concurrency.memory_total, 120);
});
