import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createServer } from "../src/server.js";
import { newWebLinkContext, runWithWebLinkContext } from "../src/lib/web-link.js";
import { callToolWithSkillActivation } from "./helpers.mjs";

const ENV_KEYS = [
  "PAE_MCP_DATA_ROOT", "PAE_MCP_GROUP", "PAE_MCP_WEB_URL",
  "PAE_WEB_LINK_ALLOW_UNPAIRED",
];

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
  const client = new Client({ name: "pae-mcp-web-apply-test", version: "1.0.0" });
  await client.connect(clientTransport);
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

const DEFAULT_CONTEXT = {
  group_id: "web-sched",
  group_name: "调度组",
  ready: true,
  page: { id: "vllm-scheduler", title: "调度仿真", route: "#vllm-scheduler" },
  page_state: {
    ready: true,
    dataset: "4096_128",
    pd_mode: "colocated",
    precision: "scheduler",
    params: { mnbt: 8192, mns: 256, client_c: 64, mode: "closed" },
    metrics: { done: 512, preempts: 2, ttft_mean: 1.2 },
  },
  workbench: {
    ready: true,
    groups: [
      {
        id: "web-sched",
        name: "数据组 2",
        sources: [
          { type: "log", name: "log2.log" },
          { type: "plot", name: "gsm8kdataset_plot.html" },
          { type: "stats", name: "aisbench.log" },
        ],
        mcp: { status: "needs_root", registered: false, local_group: "web-sched", error: "本机数据根未授权" },
      },
      {
        id: "web-other",
        name: "数据组 1",
        sources: [{ type: "host", name: "sample.ftrace" }],
        mcp: { status: "ready", registered: true, local_group: "other", root_id: "root-1", root_name: "data-root" },
      },
    ],
  },
  recent_actions: [],
};

function startApplyRelay(overrides = {}) {
  const relay = {
    sessionId: "wl-apply-session",
    pairCode: "APPLY-1234",
    agentToken: "agent-token-should-not-leak",
    paired: false,
    browserConnected: true,
    selectionVersion: 5,
    context: JSON.parse(JSON.stringify(DEFAULT_CONTEXT)),
    bindings: [],
    commands: new Map(),
    applyError: null, // { status, code, message }
    requestSeq: 0,
  };
  if (overrides.context) relay.context = overrides.context;
  if (overrides.bindings) relay.bindings = overrides.bindings;
  if (overrides.applyError) relay.applyError = overrides.applyError;

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    let body = {};
    if (chunks.length) {
      try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")); } catch { body = {}; }
    }
    const json = (status, payload) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(payload));
    };
    if (req.method === "POST" && url.pathname === "/api/v1/web-link/claim") {
      if (!relay.pairCode || body.code !== relay.pairCode) {
        json(404, { ok: false, error: { code: "pair_code_invalid", message: "配对码不存在或已失效" } });
        return;
      }
      relay.paired = true;
      relay.pairCode = null;
      json(200, {
        ok: true, session_id: relay.sessionId, agent_token: relay.agentToken,
        agent_name: "pae-mcp", selection_version: relay.selectionVersion,
        status: relay.browserConnected ? "connected" : "browser_disconnected",
      });
      return;
    }
    // 免配对模式端点（无 token）
    if (req.method === "GET" && url.pathname === "/api/v1/web-link/sessions") {
      json(200, {
        ok: true,
        sessions: [{
          session_id: relay.sessionId,
          paired: relay.paired,
          selection_version: relay.selectionVersion,
          group_id: relay.context.group_id || null,
          group_name: relay.context.group_name || null,
          page_id: (relay.context.page && relay.context.page.id) || null,
          last_browser_poll: Date.now() / 1000,
        }],
      });
      return;
    }
    const adoptMatch = /^\/api\/v1\/web-link\/sessions\/([^/]+)\/adopt$/.exec(url.pathname);
    if (req.method === "POST" && adoptMatch) {
      relay.paired = true;
      json(200, {
        ok: true,
        session_id: relay.sessionId,
        agent_token: relay.agentToken,
        agent_name: "pae-mcp-local",
        selection_version: relay.selectionVersion,
        status: "connected",
      });
      return;
    }
    const token = req.headers["x-pae-link-token"];
    if (token !== relay.agentToken) {
      json(401, { ok: false, error: { code: "unauthorized", message: "会话令牌无效" } });
      return;
    }
    if (req.method === "GET" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/state`) {
      const groupId = relay.context && relay.context.group_id ? relay.context.group_id : null;
      const binding = groupId ? relay.bindings.find((item) => item.web_group_id === groupId) || null : null;
      json(200, {
        ok: true,
        session_id: relay.sessionId,
        paired: relay.paired,
        status: relay.paired ? (relay.browserConnected ? "connected" : "browser_disconnected") : "not_paired",
        agent_name: "pae-mcp",
        browser_connected: relay.browserConnected,
        selection_version: relay.selectionVersion,
        context: relay.context,
        web_group_id: groupId,
        binding,
        bindings: relay.bindings,
        pair_expires_at: Math.floor(Date.now() / 1000) + 600,
      });
      return;
    }
    if (req.method === "POST" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/apply`) {
      if (relay.applyError) {
        json(relay.applyError.status, {
          ok: false,
          error: { code: relay.applyError.code, message: relay.applyError.message },
        });
        return;
      }
      const kind = body.kind === "memory_params" ? "memory_params" : "scheduler_params";
      relay.requestSeq += 1;
      const requestId = `req-${relay.requestSeq}`;
      const applied = kind === "memory_params"
        ? {
          ready: true,
          result: {
            ok: true, caliber: "estimate",
            assumptions: { model: body.params.model || "Qwen3-32B", tp: body.params.tp || 2 },
            gib: { available_kv: 64.8, weight_per_rank: 16 },
            concurrency: { effective: 61, max_num_seqs: 32 },
          },
          error: null,
        }
        : {
          ready: true,
          params: {
            mnbt: body.params.mnbt != null ? body.params.mnbt : 8192,
            mns: 256,
            mml: 8192,
            kv_tokens: 1000000000,
            block_size: 16,
            chunked: true,
            policy: "fcfs",
            mode: body.params.mode || "closed",
            client_c: body.params.client_c != null ? body.params.client_c : 64,
            req_num: 0,
            pd_mode: "colocated",
          },
          metrics: {
            n: 512, done: 512, capped: 0, preempts: 3,
            sim_dur: 0.052,
            ttft_mean: 0.42, ttft_p50: 0.2, ttft_p90: 0.9, ttft_p99: 1.3,
            tpot_mean: 0.031, tpot_p50: 0.02, tpot_p90: 0.05,
            e2e_mean: 2.0, e2e_p50: 1.2,
            throughput: 34.5, out_tok: 153600,
          },
          dataset: "4096_128",
          pd_mode: "colocated",
          precision: "scheduler",
          error: null,
        };
      relay.commands.set(requestId, {
        request_id: requestId,
        status: "done",
        kind,
        web_group_id: relay.context.group_id,
        result: { ok: true, applied },
      });
      json(200, {
        ok: true, request_id: requestId, status: "pending", kind,
        expected_version: relay.selectionVersion, web_group_id: relay.context.group_id,
        expires_at: Math.floor(Date.now() / 1000) + 30,
      });
      return;
    }
    const commandMatch = /^\/api\/v1\/web-link\/sessions\/[^/]+\/commands\/([^/]+)$/.exec(url.pathname);
    if (req.method === "GET" && commandMatch) {
      const command = relay.commands.get(commandMatch[1]);
      if (!command) {
        json(404, { ok: false, error: { code: "command_not_found", message: "定位请求不存在或已清理" } });
        return;
      }
      json(200, { ok: true, ...command });
      return;
    }
    json(404, { ok: false, error: { code: "not_found", message: "没有这个路由" } });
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

test("get_workbench_mounts 无数据根也能读网页工作台挂载清单与本地登记状态", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("get_workbench_mounts", {});
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.configured, true);
        assert.equal(r.data.paired, true);
        assert.equal(r.data.data_root_configured, false, "未配置 PAE_MCP_DATA_ROOT 仍返回清单");
        assert.equal(r.data.web_group_id, "web-sched");
        const groups = r.data.workbench.groups;
        assert.ok(Array.isArray(groups) && groups.length === 2);
        const sched = groups.find((item) => item.web_group_id === "web-sched");
        assert.equal(sched.name, "数据组 2");
        const types = sched.sources.map((item) => `${item.type}:${item.name}`);
        assert.ok(types.includes("log:log2.log"), types.join(","));
        assert.ok(types.includes("plot:gsm8kdataset_plot.html"), types.join(","));
        assert.equal(sched.mcp.status, "needs_root");
        assert.equal(sched.mcp.registered, false);
        assert.match(sched.mcp.error || "", /未授权/);
        const other = groups.find((item) => item.web_group_id === "web-other");
        assert.equal(other.sources[0].type, "host");
        assert.equal(other.sources[0].name, "sample.ftrace");
        assert.equal(other.mcp.status, "ready");
        assert.equal(r.text.includes(relay.relay.agentToken), false, "不泄漏会话令牌");
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("get_workbench_mounts 配置数据根时 data_root_configured=true；未配对返回可操作提示", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv({
      PAE_MCP_DATA_ROOT: "C:/srv/pae-data",
      PAE_MCP_GROUP: "",
      PAE_MCP_WEB_URL: relay.url,
      pairCode: relay.relay.pairCode,
    }, async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("get_workbench_mounts", {});
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.data_root_configured, true);
      } finally {
        await close();
      }
    });
    await withEnv(webEnv("", ""), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const notConfigured = await call("get_workbench_mounts", {});
        assert.equal(notConfigured.data.configured, false);
        assert.match(notConfigured.data.hint, /PAE_MCP_WEB_URL/);
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("apply_scheduler_params 回执保留精确值 8888，返回 done/preempts 与带单位均值和尾延迟", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("apply_scheduler_params", {
          mnbt: 8888,
          client_c: 64,
          mode: "closed",
        });
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.ok, true);
        assert.equal(r.data.status, "applied");
        assert.equal(r.data.applied_params.mnbt, 8888, "数字输入不被滑块步长舍入");
        assert.equal(r.data.applied_params.mode, "closed");
        assert.equal(r.data.applied_params.client_c, 64, "固定客户端负载");
        assert.equal(r.data.done, 512);
        assert.equal(r.data.preempts, 3);
        assert.equal(r.data.ttft.unit, "s");
        assert.equal(r.data.ttft.mean_s, 0.42);
        assert.equal(r.data.ttft.p50_s, 0.2);
        assert.equal(r.data.ttft.p90_s, 0.9);
        assert.equal(r.data.ttft.p99_s, 1.3, "尾延迟与均值分开返回");
        assert.equal(r.data.tpot.unit, "s");
        assert.equal(r.data.tpot.mean_s, 0.031);
        assert.equal(r.data.throughput.unit, "req/s");
        assert.equal(r.data.precision, "scheduler");
        assert.equal(r.data.web_group_id, "web-sched");
        assert.equal(r.text.includes(relay.relay.agentToken), false);
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("apply_scheduler_params 空参数拒绝；组切换 409 拒绝；页面拒绝回执透传", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const empty = await call("apply_scheduler_params", {});
        assert.equal(empty.result.isError, true, empty.text);
        assert.equal(empty.data.error.code, "invalid_argument");

        // 页面已切组：中继返回 group_mismatch 409 → 工具报错，不落到新目标
        relay.relay.applyError = { status: 409, code: "group_mismatch", message: "网页当前数据组已切换，拒绝把旧请求应用到新数据组" };
        const mismatched = await call("apply_scheduler_params", { mnbt: 4096, expected_group_id: "web-old" });
        assert.equal(mismatched.result.isError, true, mismatched.text);
        assert.equal(mismatched.data.error.code, "group_mismatch");
        relay.relay.applyError = null;
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("apply_memory_params 回执返回页面 result（gib / concurrency）", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv(webEnv(relay.url, relay.relay.pairCode), async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("apply_memory_params", {
          model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
        });
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.ok, true);
        assert.equal(r.data.status, "applied");
        assert.equal(r.data.kind, "memory_params");
        assert.equal(r.data.result.caliber, "estimate");
        assert.equal(r.data.result.concurrency.effective, 61);
        assert.equal(r.data.result.gib.available_kv, 64.8);
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});

test("免配对模式：未配置配对码时自动接管在线网页会话，可读工作台清单", { timeout: 20000 }, async () => {
  const relay = await startApplyRelay();
  try {
    await withEnv({
      PAE_MCP_DATA_ROOT: "",
      PAE_MCP_GROUP: "",
      PAE_MCP_WEB_URL: relay.url,
      PAE_WEB_LINK_ALLOW_UNPAIRED: "1",
    }, async (pairCode) => {
      const { call, close } = await connectInProcess(pairCode);
      try {
        const r = await call("get_workbench_mounts", {});
        assert.equal(r.result.isError, undefined, r.text);
        assert.equal(r.data.paired, true, "未配对但自动接管成功");
        assert.equal(r.data.web_group_id, "web-sched");
        assert.ok(r.data.workbench.groups.some((item) => item.name === "数据组 2"));
        // 接管后应用工具同样可用
        const applied = await call("apply_scheduler_params", { mnbt: 8888 });
        assert.equal(applied.result.isError, undefined, applied.text);
        assert.equal(applied.data.applied_params.mnbt, 8888);
      } finally {
        await close();
      }
    });
  } finally {
    await relay.close();
  }
});
