import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";
import {
  addProfilingZip, addSchedulerGroup, hasAbsolutePath, makeTempRoot, removeTempRoot, writeManifest,
} from "./fixtures.mjs";

test("estimate_memory 在没有数据根时也能按显式参数计算并锁定核心数值", async () => {
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: "", PAE_MCP_GROUP: "" } });
  try {
    const r = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
      checkpoint_weight_gb_per_npu: 16,
    });
    assert.equal(r.result.isError, undefined, r.text);
    assert.equal(r.data.ok, true);
    assert.equal(r.data.model, "Qwen3-32B");
    assert.equal(r.data.weight.source, "explicit");
    assert.equal(r.data.weight.checkpoint_weight_gb_per_npu, 16);
    assert.equal(r.data.input.quantization, "w8a8");
    assert.equal(r.data.input.device_type, "950DT");
    assert.equal(r.data.input.serving.tp, 2);
    assert.equal(r.data.gib.npu_hbm, 96);
    assert.equal(r.data.gib.vllm_budget, 82.575);
    assert.equal(r.data.gib.weight_per_rank, 16);
    assert.equal(r.data.gib.available_kv, 64.8328);
    assert.equal(r.data.pool.tokens, 531070);
    assert.equal(r.data.pool.usable_blocks, 4148);
    assert.equal(r.data.concurrency.effective, 61);
    assert.equal(hasAbsolutePath(r.data), false);
  } finally {
    await transport.close();
  }
});

test("estimate_memory 同时返回明确的总并发与每 rank 并发字段", async () => {
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: "", PAE_MCP_GROUP: "" } });
  try {
    const result = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B",
      tp: 2,
      dp: 2,
      num_npus: 4,
      input_len: 8192,
      output_len: 512,
      checkpoint_weight_gb_per_npu: 16,
    });
    assert.equal(result.result.isError, undefined, result.text);
    assert.equal(result.data.concurrency.effective_total, 120);
    assert.equal(result.data.concurrency.effective_per_rank, 60);
    assert.equal(result.data.concurrency.effective, 120);
    assert.equal(result.data.concurrency.memory_total, 120);
    assert.equal(result.data.concurrency.memory_per_rank, 60);
    assert.equal(result.data.concurrency.max_num_seqs_total, 128);
    assert.equal(result.data.concurrency.max_num_seqs_per_rank, 64);
    assert.equal(result.data.concurrency.blocks.admission_required, 64);
    assert.equal(result.data.concurrency.prefill.per_rank, 64);
    assert.equal(result.data.concurrency.decode.per_rank, 60);
    assert.equal(result.data.caliber, "estimate");
    assert.equal(result.data.assumptions.model, "Qwen3-32B");
    assert.ok(Array.isArray(result.data.warnings));
    assert.equal(result.data.pool.kv_bytes_per_token, 262144);
    assert.equal(result.data.pool.bytes_per_token, 262144);
    assert.equal(result.data.pool.max_sequence_tokens, 32768);
  } finally {
    await transport.close();
  }
});

test("estimate_memory 缺模型/未知模型返回可读错误，不把缺失当成 0", async () => {
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: "", PAE_MCP_GROUP: "" } });
  try {
    const missing = await callTool(client, "estimate_memory", { checkpoint_weight_gb_per_npu: 16 });
    assert.equal(missing.result.isError, true);
    assert.equal(missing.data.ok, false);
    assert.equal(missing.data.error.code, "missing_argument");
    assert.match(missing.data.error.message, /缺少 model/);

    const unknown = await callTool(client, "estimate_memory", {
      model: "不存在的模型-xyz", checkpoint_weight_gb_per_npu: 16,
    });
    assert.equal(unknown.result.isError, true);
    assert.equal(unknown.data.error.code, "unknown_model");
    assert.ok(Array.isArray(unknown.data.error.details?.models));
    assert.ok(unknown.data.error.details.models.length > 0);

    const badKey = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", checkpoint_weight_gb_per_npu: 16, tp: 0,
    });
    assert.equal(badKey.result.isError, true);
    assert.equal(badKey.data.error.code, "invalid_argument");
  } finally {
    await transport.close();
  }
});

test("显存预填区分空组缺失与 Profiling/服务日志来源", fixtureOptions.profilingAndScheduler, async () => {
  const root = await makeTempRoot();
  await addProfilingZip(root, "prof");
  await addSchedulerGroup(root, "sched", { mode: "colocated", withStats: true });
  await writeManifest(root, "empty", { name: "空组" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const empty = await callTool(client, "get_memory_context", { group: "empty" });
    assert.equal(empty.result.isError, undefined, empty.text);
    assert.equal(empty.data.ready, false);
    assert.deepEqual(empty.data.params, {});
    assert.deepEqual(empty.data.missing, ["memory 参数 / serviceLog"]);

    const prof = await callTool(client, "get_memory_context", { group: "prof" });
    assert.equal(prof.result.isError, undefined, prof.text);
    assert.equal(prof.data.ready, true);
    assert.equal(prof.data.params.model, "GLM5.1");
    assert.equal(prof.data.sources.model, "profiling");

    const sched = await callTool(client, "get_memory_context", { group: "sched" });
    assert.equal(sched.result.isError, undefined, sched.text);
    assert.equal(sched.data.ready, true);
    assert.equal(sched.data.params.model, "Qwen3.5-27B");
    assert.equal(sched.data.sources.model, "serviceLog");
    assert.equal(sched.data.params.tp, 2);
    assert.equal(sched.data.params.max_model_len, 133120);
    assert.equal(sched.data.params.max_num_batched_tokens, 4096);
    assert.equal(sched.data.params.num_speculative_tokens, 3);

    const profEstimate = await callTool(client, "estimate_memory", {
      group: "prof", checkpoint_weight_gb_per_npu: 16, input_len: 4096, output_len: 256,
    });
    assert.equal(profEstimate.result.isError, undefined, profEstimate.text);
    assert.equal(profEstimate.data.model, "GLM-5.1");
    assert.equal(profEstimate.data.prefill.group, "prof");
    assert.equal(profEstimate.data.prefill.sources.model, "profiling");
    assert.equal(profEstimate.data.input.serving.tp, 8);
    assert.equal(profEstimate.data.gib.available_kv, 70.642);
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("并行请求不同数据组时显存预填不会串组", async () => {
  const root = await makeTempRoot();
  await writeManifest(root, "alpha", {
    name: "alpha",
    memory: {
      model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
      checkpoint_weight_gb_per_npu: 16,
    },
  });
  await writeManifest(root, "beta", {
    name: "beta",
    memory: {
      model: "GLM-5.1", tp: 4, num_npus: 4, input_len: 4096, output_len: 128,
      checkpoint_weight_gb_per_npu: 8,
    },
  });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  const expected = {
    alpha: { model: "Qwen3-32B", tp: 2, npus: 2, len: 8192, weight: 16 },
    beta: { model: "GLM-5.1", tp: 4, npus: 4, len: 4096, weight: 8 },
  };
  try {
    const jobs = [];
    for (let index = 0; index < 10; index += 1) {
      const group = index % 2 === 0 ? "alpha" : "beta";
      jobs.push(callTool(client, "estimate_memory", { group }).then((result) => ({ group, result })));
    }
    const settled = await Promise.all(jobs);
    for (const { group, result } of settled) {
      assert.equal(result.result.isError, undefined, `${group}: ${result.text}`);
      const want = expected[group];
      assert.equal(result.data.model, want.model, group);
      assert.equal(result.data.input.serving.tp, want.tp, group);
      assert.equal(result.data.input.num_npus, want.npus, group);
      assert.equal(result.data.input.input_len, want.len, group);
      assert.equal(result.data.weight.checkpoint_weight_gb_per_npu, want.weight, group);
      assert.equal(result.data.prefill.group, group);
      assert.equal(result.data.prefill.sources.model, "memory");
    }
    const missingGroup = await callTool(client, "estimate_memory", { group: "gamma" });
    assert.equal(missingGroup.result.isError, true);
    assert.equal(missingGroup.data.error.code, "missing_group");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("estimate_memory 显式参数覆盖组内 memory 配置", async () => {
  const root = await makeTempRoot();
  await writeManifest(root, "override", {
    name: "override",
    memory: { model: "Qwen3-32B", tp: 2, num_npus: 2, checkpoint_weight_gb_per_npu: 16 },
  });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "override" } });
  try {
    const r = await callTool(client, "estimate_memory", {
      tp: 4, num_npus: 4, model: "GLM-5.1", checkpoint_weight_gb_per_npu: 8, input_len: 2048,
    });
    assert.equal(r.result.isError, undefined, r.text);
    assert.equal(r.data.model, "GLM-5.1");
    assert.equal(r.data.input.serving.tp, 4);
    assert.equal(r.data.input.num_npus, 4);
    assert.equal(r.data.input.input_len, 2048);
    assert.equal(r.data.weight.checkpoint_weight_gb_per_npu, 8);
    assert.equal(r.data.prefill.group, "override");
    assert.equal(r.data.prefill.sources.model, "memory");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("显式 checkpoint 权重形状校验与安全错误信息", async () => {
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: "", PAE_MCP_GROUP: "" } });
  try {
    const r = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", tp: 2, num_npus: 2, checkpoint_weight_gb_per_npu: 16,
      quantization: "int4",
    });
    assert.equal(r.result.isError, true);
    assert.equal(r.data.error.code, "invalid_argument");
    assert.match(r.data.error.message, /quantization/);

    const excessive = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", tp: 2, num_npus: 2, checkpoint_weight_gb_per_npu: 16, gpu_memory_utilization: 1.2,
    });
    assert.equal(excessive.result.isError, true);
    assert.equal(excessive.data.error.code, "invalid_argument");
  } finally {
    await transport.close();
  }
});
