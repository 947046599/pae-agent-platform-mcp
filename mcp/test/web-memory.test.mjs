import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createServer } from "../src/server.js";
import { callToolWithSkillActivation } from "./helpers.mjs";
import { newWebLinkContext, runWithWebLinkContext } from "../src/lib/web-link.js";
import { makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";

const ENV_KEYS = ["PAE_MCP_DATA_ROOT", "PAE_MCP_GROUP", "PAE_MCP_WEB_URL"];

async function withEnv({ pairCode, ...env }, fn) {
  const saved = {};
  for (const key of ENV_KEYS) saved[key] = process.env[key];
  for (const key of ENV_KEYS) delete process.env[key];
  Object.assign(process.env, env);
  try {
    return await fn(pairCode);
  } finally {
    for (const key of ENV_KEYS) {
      if (saved[key] === undefined) delete process.env[key];
      else process.env[key] = saved[key];
    }
  }
}

async function connectInProcess(pairCode) {
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const server = createServer();
  await server.connect(serverTransport);
  const client = new Client({ name: "pae-mcp-memory-test", version: "1.0.0" });
  await client.connect(clientTransport);
  // 每个样本独立 web-link 上下文，避免进程内复用 GLOBAL_CONTEXT 的旧 activeSession
  const webLink = newWebLinkContext();
  if (pairCode) {
    const paired = await runWithWebLinkContext(webLink, () => callTool(client, "pair_web_session", { code: pairCode }));
    assert.equal(paired.result.isError, undefined, paired.text);
  }
  return {
    call: (name, args = {}) => runWithWebLinkContext(webLink, () => callTool(client, name, args)),
    async close() {
      await client.close();
      await server.close();
    },
  };
}

async function callTool(client, name, args = {}) {
  const result = await callToolWithSkillActivation(client, name, args);
  const text = (result.content || []).filter((c) => c.type === "text").map((c) => c.text).join("\n");
  return { result, text, data: result.structuredContent };
}

/* 网页联动中继（最小实现）：claim 配对 + state 返回固定上下文（默认显存计算页）。 */
function startMemoryRelay(overrides = {}) {
  const relay = {
    sessionId: "wl-mem-session",
    pairCode: "MEMO-1234",
    agentToken: "agent-memory-token-should-not-leak",
    paired: false,
    browserConnected: true,
    selectionVersion: 3,
    context: null,
  };
  const defaultContext = {
    group_id: "web-mem-group",
    group_name: "网页显存组",
    ready: true,
    page: { id: "kv-calculator", title: "显存计算", route: "#kv-calculator" },
    page_state: {
      ready: true,
      model: "Qwen3-32B",
      quantization: "w8a8",
      device_type: "A2",
      num_npus: 2,
      tp: 2,
      input_len: 8192,
      output_len: 512,
      error: null,
      has_result: true,
      result: {
        ok: true,
        caliber: "estimate",
        assumptions: { model: "Qwen3-32B", quantization: "w8a8", tp: 2, input_len: 8192 },
        combo: { dp: 1, tp: 2, ep: 2, label: "TP2" },
        gib: { weight_per_rank: 16, available_kv: 64.8328, npu_hbm: 96, vllm_budget: 82.575 },
        pool: { tokens: 531070, usable_blocks: 4148, block_size: 128 },
        concurrency: {
          effective: 61, memory: 30, max_num_seqs: 32, max_num_seqs_per_rank: 16,
          vllm: 128, max_model_len_vllm: 128, typical: 64,
        },
      },
    },
    recent_actions: [],
  };
  relay.context = JSON.parse(JSON.stringify(defaultContext));
  if (overrides.context) relay.context = overrides.context;
  relay.bindings = Array.isArray(overrides.bindings) ? overrides.bindings : [];

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    let body = {};
    if (chunks.length) {
      try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")); } catch { body = {}; }
    }
    if (req.method === "POST" && url.pathname === "/api/v1/web-link/claim") {
      if (!relay.pairCode || body.code !== relay.pairCode) {
        res.writeHead(404, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: false, error: { code: "pair_code_invalid", message: "配对码不存在或已失效" } }));
        return;
      }
      relay.paired = true;
      relay.pairCode = null;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        ok: true, session_id: relay.sessionId, agent_token: relay.agentToken,
        agent_name: "pae-mcp", selection_version: relay.selectionVersion,
        status: relay.browserConnected ? "connected" : "browser_disconnected",
      }));
      return;
    }
    const token = req.headers["x-pae-link-token"];
    if (token !== relay.agentToken) {
      res.writeHead(401, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: { code: "unauthorized", message: "会话令牌无效" } }));
      return;
    }
    if (req.method === "GET" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/state`) {
      const groupId = relay.context && relay.context.group_id ? relay.context.group_id : null;
      const binding = groupId ? relay.bindings.find((item) => item.web_group_id === groupId) || null : null;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        ok: true,
        session_id: relay.sessionId,
        paired: relay.paired,
        status: relay.paired
          ? (relay.browserConnected ? "connected" : "browser_disconnected")
          : "not_paired",
        agent_name: "pae-mcp",
        browser_connected: relay.browserConnected,
        selection_version: relay.selectionVersion,
        context: relay.context,
        web_group_id: groupId,
        binding,
        bindings: relay.bindings,
        pair_expires_at: Math.floor(Date.now() / 1000) + 600,
      }));
      return;
    }
    res.writeHead(404, { "content-type": "application/json" });
    res.end(JSON.stringify({ ok: false, error: { code: "not_found", message: "没有这个路由" } }));
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      resolve({
        relay,
        url: `http://127.0.0.1:${address.port}`,
        async close() {
          await new Promise((done) => {
            server.close(done);
            server.closeAllConnections?.();
          });
        },
      });
    });
  });
}

function webEnv(url, pairCode) {
  return {
    PAE_MCP_DATA_ROOT: "",
    PAE_MCP_GROUP: "",
    PAE_MCP_WEB_URL: url || "",
    pairCode,
  };
}

test("已配对在线且当前页为显存计算时，get_memory_context 返回网页实时状态（无需数据根/绑定）", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const ctx = await call("get_memory_context", {});
        assert.equal(ctx.result.isError, undefined, ctx.text);
        assert.equal(ctx.data.ok, true);
        assert.equal(ctx.data.source, "web");
        assert.equal(ctx.data.group, null);
        assert.equal(ctx.data.ready, true);
        assert.equal(ctx.data.params.model, "Qwen3-32B");
        assert.equal(ctx.data.params.tp, 2);
        assert.equal(ctx.data.params.num_npus, 2);
        assert.equal(ctx.data.sources.model, "web");
        assert.equal(ctx.data.sources.tp, "web");
        assert.equal(ctx.data.result.caliber, "estimate");
        assert.equal(ctx.data.result.concurrency.effective, 61);
        assert.equal(ctx.data.result.concurrency.effective_total, 61);
        assert.equal(ctx.data.result.concurrency.memory_total, 30);
        assert.equal(ctx.data.result.concurrency.max_num_seqs_total, 32);
        assert.equal(ctx.data.result.concurrency.max_num_seqs, 32);
        // vllm 参考口径保留但不等同有效上限
        assert.equal(ctx.data.result.concurrency.vllm, 128);
        assert.notEqual(ctx.data.result.concurrency.vllm, ctx.data.result.concurrency.effective);
        assert.equal(ctx.data.web.page.id, "kv-calculator");
        assert.equal(ctx.data.web.group_id, "web-mem-group");
        assert.equal(ctx.text.includes(relay.relay.agentToken), false);

        // group:null 视为未传，仍走网页实时状态
        const nullGroup = await call("get_memory_context", { group: null });
        assert.equal(nullGroup.result.isError, undefined, nullGroup.text);
        assert.equal(nullGroup.data.source, "web");
        assert.equal(nullGroup.data.params.model, "Qwen3-32B");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("estimate_memory 无显式 group 时按网页已验证参数计算，显式参数覆盖网页输入", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("estimate_memory", {});
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.ok, true);
        assert.equal(r.data.model, "Qwen3-32B");
        assert.equal(r.data.input.serving.tp, 2);
        assert.equal(r.data.input.num_npus, 2);
        assert.equal(r.data.weight.checkpoint_weight_gb_per_npu, 16);
        assert.equal(r.data.prefill.group, null);
        assert.equal(r.data.prefill.source, "web");
        assert.equal(r.data.prefill.sources.model, "web");

        const nullGroup = await call("estimate_memory", { group: null });
        assert.equal(nullGroup.result.isError, undefined, nullGroup.text);
        assert.equal(nullGroup.data.prefill.source, "web");
        assert.equal(nullGroup.data.model, "Qwen3-32B");

        const overridden = await call("estimate_memory", {
          output_len: 2048, tp: 4, num_npus: 4, checkpoint_weight_gb_per_npu: 8,
        });
        assert.equal(overridden.result.isError, undefined, overridden.text);
        assert.equal(overridden.data.input.serving.tp, 4);
        assert.equal(overridden.data.input.num_npus, 4);
        assert.equal(overridden.data.input.output_len, 2048);
        assert.equal(overridden.data.weight.checkpoint_weight_gb_per_npu, 8);
        assert.equal(overridden.data.prefill.source, "web");
        assert.equal(overridden.data.prefill.sources.tp, "web");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("网页显存页空白/计算失败时不把默认数据当当前页，报告可操作状态", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay({
    context: {
      group_id: "web-mem-group",
      group_name: "网页显存组",
      ready: true,
      page: { id: "kv-calculator", title: "显存计算", route: "#kv-calculator" },
      page_state: {
        ready: true, model: null, quantization: null, device_type: "A2",
        num_npus: 2, tp: 2, input_len: null, output_len: null,
        error: "当前页面还没有可用的显存参数", has_result: false,
        result: {
          ok: true, caliber: "estimate",
          gib: { available_kv: 99, weight_per_rank: 99 },
          concurrency: { effective: 42 },
        },
      },
      recent_actions: [],
    },
  });
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const ctx = await call("get_memory_context", {});
        assert.equal(ctx.result.isError, undefined, ctx.text);
        assert.equal(ctx.data.source, "web");
        assert.equal(ctx.data.ready, false);
        assert.equal(ctx.data.result, null, "页面报错时不返回陈旧 result");
        assert.equal("checkpoint_weight_gb_per_npu" in ctx.data.sources, false,
          "无效 result 不继承每卡权重");
        assert.match(ctx.data.error, /还没有可用的显存参数/);
        assert.ok(Array.isArray(ctx.data.missing) && ctx.data.missing.length > 0);

        const empty = await call("estimate_memory", {});
        assert.equal(empty.result.isError, true, empty.text);
        assert.equal(empty.data.error.code, "web_memory_incomplete");
        assert.match(empty.data.error.message, /显式|参数/);

        // 显式参数可脱离页面独立计算，不再回退默认组
        const explicit = await call("estimate_memory", {
          model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
          checkpoint_weight_gb_per_npu: 16,
        });
        assert.equal(explicit.result.isError, undefined, explicit.text);
        assert.equal(explicit.data.model, "Qwen3-32B");
        assert.equal(explicit.data.weight.checkpoint_weight_gb_per_npu, 16);
        assert.equal("checkpoint_weight_gb_per_npu" in explicit.data.prefill.sources, false,
          "空白页显式估算也不携带无效 result 的权重");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("已配对但当前页不是显存计算时，显存工具报告可操作状态；显式参数仍可独立计算", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay({
    context: {
      group_id: "web-prof-group",
      group_name: "网页负载组",
      ready: true,
      page: { id: "workload-analysis", title: "AI负载分析", route: "#workload-analysis" },
      page_state: { ready: true, dataset_id: "ds" },
      recent_actions: [],
    },
  });
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const ctx = await call("get_memory_context", {});
        assert.equal(ctx.result.isError, true, ctx.text);
        assert.equal(ctx.data.error.code, "web_memory_page_unavailable");
        assert.match(ctx.data.error.message, /显存计算/);

        const empty = await call("estimate_memory", {});
        assert.equal(empty.result.isError, true, empty.text);
        assert.equal(empty.data.error.code, "web_memory_page_unavailable");

        const explicit = await call("estimate_memory", {
          model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
          checkpoint_weight_gb_per_npu: 16,
        });
        assert.equal(explicit.result.isError, undefined, explicit.text);
        assert.equal(explicit.data.model, "Qwen3-32B");
        assert.equal("prefill" in explicit.data, false, "页面不可用时不拼入默认组预填");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("断线时显存工具报告可操作状态；显式参数仍可独立计算；中继不可达返回 web_unreachable", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay();
  await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
    const { call, close } = await connectInProcess(pairCode);
    try {
      relay.relay.browserConnected = false;
      const ctx = await call("get_memory_context", {});
      assert.equal(ctx.result.isError, true, ctx.text);
      assert.equal(ctx.data.error.code, "web_disconnected");

      const empty = await call("estimate_memory", {});
      assert.equal(empty.result.isError, true, empty.text);
      assert.equal(empty.data.error.code, "web_disconnected");

      const explicit = await call("estimate_memory", {
        model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
        checkpoint_weight_gb_per_npu: 16,
      });
      assert.equal(explicit.result.isError, undefined, explicit.text);
      assert.equal(explicit.data.model, "Qwen3-32B");

      await relay.close();
      const unreachable = await call("get_memory_context", {});
      assert.equal(unreachable.result.isError, true, unreachable.text);
      assert.equal(unreachable.data.error.code, "web_unreachable");
    } finally {
      await close();
    }
  });
});

test("未配置/未配对时显存工具保留本地独立使用", { timeout: 20000 }, async () => {
  await withEnv(webEnv("", ""), async (pairCode) => {
    const { call, close } = await connectInProcess(pairCode);
    try {
      const ctx = await call("get_memory_context", {});
      assert.equal(ctx.result.isError, true);
      assert.match(ctx.text, /未配置|数据组|缺少/);
      const r = await call("estimate_memory", {
        model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
        checkpoint_weight_gb_per_npu: 16,
      });
      assert.equal(r.result.isError, undefined, r.text);
      assert.equal(r.data.ok, true);
    } finally {
      await close();
    }
  });
});

test("已配对但在其他页且当前网页组已有有效绑定时，显存工具沿用旧合同按绑定组返回来源", { timeout: 20000 }, async () => {
  const root = await makeTempRoot();
  await writeManifest(root, "memgroup", {
    name: "显存组",
    memory: {
      model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
      checkpoint_weight_gb_per_npu: 16,
    },
  });
  const relay = await startMemoryRelay({
    context: {
      group_id: "web-bound",
      group_name: "网页绑定组",
      ready: true,
      page: { id: "workload-analysis", title: "AI负载分析", route: "#workload-analysis" },
      page_state: { ready: true, dataset_id: "ds" },
      recent_actions: [],
    },
    bindings: [
      { web_group_id: "web-bound", local_group: "memgroup", bound_at: 1, source: "manual" },
    ],
  });
  try {
    await withEnv({
      PAE_MCP_DATA_ROOT: root,
      PAE_MCP_GROUP: "",
      PAE_MCP_WEB_URL: relay.url,
      pairCode: relay.relay.pairCode,
    }, async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const ctx = await call("get_memory_context", {});
        assert.equal(ctx.result.isError, undefined, ctx.text);
        assert.equal(ctx.data.group, "memgroup");
        assert.equal(ctx.data.sources.model, "memory");
        assert.equal(ctx.data.params.tp, 2);

        const est = await call("estimate_memory", {});
        assert.equal(est.result.isError, undefined, est.text);
        assert.equal(est.data.model, "Qwen3-32B");
        assert.equal(est.data.prefill.group, "memgroup");
        assert.equal(est.data.prefill.sources.model, "memory");

        // 显式 group 仍优先于网页绑定
        await writeManifest(root, "other", {
          name: "另一组",
          memory: {
            model: "GLM-5.1", tp: 4, num_npus: 4, input_len: 2048, output_len: 128,
            checkpoint_weight_gb_per_npu: 8,
          },
        });
        const explicit = await call("get_memory_context", { group: "other" });
        assert.equal(explicit.result.isError, undefined, explicit.text);
        assert.equal(explicit.data.group, "other");
        assert.equal(explicit.data.params.model, "GLM-5.1");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
    await removeTempRoot(root);
  }
});

test("显式更换 model / quantization 时不再沿用网页旧权重；参数不变才继承", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay(); // 默认页：Qwen3-32B / w8a8，result 权重 16
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const same = await call("estimate_memory", {});
        assert.equal(same.result.isError, undefined, same.text);
        assert.equal(same.data.prefill.sources.checkpoint_weight_gb_per_npu, "web");

        const modelChanged = await call("estimate_memory", {
          model: "GLM-5.1", checkpoint_weight_gb_per_npu: 8,
        });
        assert.equal(modelChanged.result.isError, undefined, modelChanged.text);
        assert.equal(modelChanged.data.model, "GLM-5.1");
        assert.equal("checkpoint_weight_gb_per_npu" in modelChanged.data.prefill.sources, false,
          "显式换 model 时不沿用网页旧权重");
        assert.equal(modelChanged.data.weight.checkpoint_weight_gb_per_npu, 8);

        const quantChanged = await call("estimate_memory", {
          quantization: "w4a8", checkpoint_weight_gb_per_npu: 8,
        });
        assert.equal(quantChanged.result.isError, undefined, quantChanged.text);
        assert.equal("checkpoint_weight_gb_per_npu" in quantChanged.data.prefill.sources, false,
          "显式换 quantization 时不沿用网页旧权重");
        assert.equal(quantChanged.data.weight.checkpoint_weight_gb_per_npu, 8);
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("what-if 从校验通过的最新 result 继承影响并发的既有字段，显式参数覆盖，不误用总并发", { timeout: 20000 }, async () => {
  const relay = await startMemoryRelay({
    context: {
      group_id: "web-mem-group",
      group_name: "网页显存组",
      ready: true,
      page: { id: "kv-calculator", title: "显存计算", route: "#kv-calculator" },
      page_state: {
        ready: true, model: "Qwen3-32B", quantization: "w8a8", device_type: "A2",
        num_npus: 4, tp: 2, input_len: 8192, output_len: 512,
        error: null, has_result: true,
        result: {
          ok: true, caliber: "estimate",
          assumptions: {
            model: "Qwen3-32B", quantization: "w8a8", tp: 2,
            input_len: 8192, input_len_effective: 8192,
            chat_template: "none", chat_template_calibrated: true,
            max_model_len: 32768, gpu_memory_utilization: 0.9,
          },
          combo: { dp: 2, tp: 2, ep: 4, label: "DP2 TP2 EP4" },
          gib: { weight_per_rank: 8, available_kv: 60 },
          pool: { tokens: 500000, usable_blocks: 3900, block_size: 128 },
          concurrency: {
            effective: 32, max_num_seqs: 32, max_num_seqs_per_rank: 16,
            vllm: 64, max_model_len_vllm: 64, typical: 40,
          },
        },
      },
      recent_actions: [],
    },
  });
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("estimate_memory", {});
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.input.serving.max_num_seqs, 16, "继承每 rank 配置宽，不得误用总并发");
        assert.ok(r.data.concurrency.max_num_seqs > 16, `总并发应为 16×DP，实际 ${r.data.concurrency.max_num_seqs}`);
        assert.equal(r.data.input.serving.max_model_len, 32768);
        assert.equal(r.data.input.serving.gpu_memory_utilization, 0.9);
        assert.equal(r.data.input.serving.block_size, 128);
        assert.equal(r.data.input.chat_template, "none");
        assert.equal(r.data.prefill.sources.max_num_seqs, "web");
        assert.equal(r.data.prefill.sources.max_model_len, "web");
        assert.equal(r.data.prefill.sources.gpu_memory_utilization, "web");
        assert.equal(r.data.prefill.sources.block_size, "web");

        const overridden = await call("estimate_memory", {
          max_num_seqs: 24, max_model_len: 65536, gpu_memory_utilization: 0.8,
          block_size: 64, chat_template: "chat-no-thinking",
        });
        assert.equal(overridden.result.isError, undefined, overridden.text);
        assert.equal(overridden.data.input.serving.max_num_seqs, 24);
        assert.equal(overridden.data.input.serving.max_model_len, 65536);
        assert.equal(overridden.data.input.serving.gpu_memory_utilization, 0.8);
        assert.equal(overridden.data.input.serving.block_size, 64);
        assert.equal(overridden.data.input.chat_template, "chat-no-thinking");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});
