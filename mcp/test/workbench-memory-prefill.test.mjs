import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const html = await readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");

function extractOpenAnalysis() {
  const start = html.indexOf("async function openAnalysis(tool,group){");
  assert.ok(start >= 0, "工作台应包含 openAnalysis");
  let depth = 0;
  for (let i = html.indexOf("{", start); i < html.length; i++) {
    if (html[i] === "{") depth++;
    else if (html[i] === "}" && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error("openAnalysis 未闭合");
}

test("显存页首屏预填只带模型与并行策略，服务参数沿用模型默认值", async () => {
  const calls = [];
  const run = async (tool, args) => {
    calls.push({ tool, args });
    if (tool === "get_memory_context") {
      return { params: { model: "Qwen3.5-27B", tp: 2, dp: 1, num_npus: 2, device_type: "950DT",
        max_model_len: 16384, max_num_batched_tokens: 4096, max_num_seqs: 64, block_size: 128, gpu_memory_utilization: 0.9 } };
    }
    return { html: "<html></html>", group: "demo" };
  };
  const openAnalysis = new Function("run", `return (${extractOpenAnalysis()})`)(run);
  await openAnalysis("get_memory_calculator", "demo");
  const pageArgs = calls.find(c => c.tool === "get_memory_calculator").args;
  assert.equal(pageArgs.model, "Qwen3.5-27B");
  assert.equal(pageArgs.tp, 2);
  assert.equal(pageArgs.dp, 1);
  assert.equal(pageArgs.device_type, "950DT");
  for (const key of ["max_model_len", "max_num_batched_tokens", "max_num_seqs", "block_size", "gpu_memory_utilization"]) {
    assert.equal(pageArgs[key], undefined, `首屏不应预填服务参数 ${key}`);
  }
});
