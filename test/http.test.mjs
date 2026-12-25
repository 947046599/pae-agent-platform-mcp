import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { startHttpServer } from "../src/http-server.js";
import { callToolWithSkillActivation } from "./helpers.mjs";

/* 双网页会话中继：每个配对码一个会话，令牌各归各。 */
function startTwoSessionRelay() {
  const sessions = [
    { id: "wl-http-a", code: "AAAA-1111", token: "token-a-secret", groupName: "网页组A", model: "Qwen3-32B" },
    { id: "wl-http-b", code: "BBBB-2222", token: "token-b-secret", groupName: "网页组B", model: "GLM-5.1" },
  ];
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    let body = {};
    if (chunks.length) {
      try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")); } catch { body = {}; }
    }
    if (req.method === "POST" && url.pathname === "/api/v1/web-link/claim") {
      const session = sessions.find((item) => item.code && body.code === item.code);
      if (!session) {
        res.writeHead(404, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: false, error: { code: "pair_code_invalid", message: "配对码不存在" } }));
        return;
      }
      session.code = null;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        ok: true, session_id: session.id, agent_token: session.token,
        agent_name: "pae-mcp", selection_version: 1, status: "connected",
      }));
      return;
    }
    const token = req.headers["x-pae-link-token"];
    const session = sessions.find((item) => item.token === token);
    if (!session) {
      res.writeHead(401, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: { code: "unauthorized", message: "会话令牌无效" } }));
      return;
    }
    if (req.method === "GET" && url.pathname === `/api/v1/web-link/sessions/${session.id}/state`) {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        ok: true, session_id: session.id, paired: true, status: "connected",
        agent_name: "pae-mcp", browser_connected: true, selection_version: 1,
        context: {
          group_id: session.id,
          group_name: session.groupName,
          ready: true,
          page: { id: "kv-calculator", title: "显存计算", route: "#kv-calculator" },
          page_state: { ready: true, model: session.model, num_npus: 2, tp: 2, error: null, has_result: false },
        },
        web_group_id: session.id, binding: null, bindings: [],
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
        sessions,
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

function httpConfig(token, extra = {}) {
  return {
    host: "127.0.0.1",
    port: 0,
    token,
    allowedOrigins: [],
    maxSessions: 8,
    sessionIdleMs: 60000,
    bodyLimitBytes: 1024 * 1024,
    ...extra,
  };
}

async function connectHttp(url, token) {
  const transport = new StreamableHTTPClientTransport(new URL(url), {
    requestInit: { headers: { Authorization: `Bearer ${token}` } },
  });
  const client = new Client({ name: "pae-mcp-http-test", version: "1.0.0" });
  await client.connect(transport);
  return { client, transport };
}

async function callTool(client, name, args = {}) {
  const result = await callToolWithSkillActivation(client, name, args);
  const text = (result.content || []).filter((c) => c.type === "text").map((c) => c.text).join("\n");
  return { result, text, data: result.structuredContent };
}

async function rawRequest(port, { method = "POST", path = "/mcp", headers = {}, body } = {}) {
  const res = await fetch(`http://127.0.0.1:${port}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : (typeof body === "string" ? body : JSON.stringify(body)),
  });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { json = null; }
  return { status: res.status, headers: res.headers, json, text };
}

function initializeBody(id = 1) {
  return {
    jsonrpc: "2.0", id,
    method: "initialize",
    params: {
      protocolVersion: "2025-11-25",
      capabilities: {},
      clientInfo: { name: "raw-http-test", version: "1.0.0" },
    },
  };
}

const JSON_ACCEPT = "application/json, text/event-stream";

test("HTTP 客户端可读取模型结构 HTML 资源，回包不带服务端文件路径", async (t) => {
  const server = await startHttpServer(httpConfig("model-structure-test-token"));
  const { client, transport } = await connectHttp(
    "http://127.0.0.1:" + server.port + "/mcp", "model-structure-test-token",
  );
  t.after(async () => {
    await transport.close();
    await server.close();
  });

  const result = await callTool(client, "get_model_structure", { model: "DeepSeek-V4-Pro" });
  assert.equal(result.result.isError, undefined, result.text);
  assert.equal(result.data.artifact.local_path, undefined);
  const linked = result.result.content.find((item) => item.type === "resource_link");
  assert.equal(linked.uri, result.data.artifact.uri);
  const { contents: [resource] } = await client.readResource({ uri: linked.uri });
  assert.equal(resource.mimeType, "text/html");
  assert.match(resource.text, /<body\b[^>]*data-model="deepseek_v4_pro"[^>]*data-version="0\.30"/);
  assert.doesNotMatch(resource.text, /<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=/i);
});

test("真实 SDK 经 Streamable HTTP 完成 initialize / tools/list / tools/call", async () => {
  const server = await startHttpServer(httpConfig("http-token-1"));
  const url = `http://127.0.0.1:${server.port}/mcp`;
  const { client, transport } = await connectHttp(url, "http-token-1");
  try {
    const listed = await client.listTools();
    const names = listed.tools.map((t) => t.name);
    for (const name of ["estimate_memory", "get_web_context", "pair_web_session", "activate_skill", "list_skills"]) {
      assert.ok(names.includes(name), `HTTP 工具列表缺少 ${name}`);
    }
    const r = await callTool(client, "estimate_memory", {
      model: "Qwen3-32B", tp: 2, num_npus: 2, input_len: 8192, output_len: 512,
      checkpoint_weight_gb_per_npu: 16,
    });
    assert.equal(r.result.isError, undefined, r.text);
    assert.equal(r.data.ok, true);
    assert.equal(r.data.concurrency.effective, 61);
  } finally {
    await client.close();
    await server.close();
  }
});

test("HTTP 鉴权：无令牌/错误令牌拒绝，健康检查可用", async () => {
  const server = await startHttpServer(httpConfig("http-token-2"));
  try {
    const noAuth = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT },
      body: initializeBody(1),
    });
    assert.equal(noAuth.status, 401);
    assert.equal("ok" in noAuth.json, false);
    assert.equal(noAuth.json.code, "UNAUTHORIZED");
    assert.ok(typeof noAuth.json.requestId === "string" && noAuth.json.requestId.length > 0);
    assert.ok(typeof noAuth.json.message === "string" && noAuth.json.message.length > 0);

    const wrong = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT, authorization: "Bearer wrong-token" },
      body: initializeBody(1),
    });
    assert.equal(wrong.status, 401);
    assert.equal(wrong.json.code, "UNAUTHORIZED");

    const health = await rawRequest(server.port, { method: "GET", path: "/healthz" });
    assert.equal(health.status, 200);
    assert.equal(health.json.ok, true);
    assert.equal(health.json.status, "ok");
    assert.ok(Number.isInteger(health.json.sessions));
  } finally {
    await server.close();
  }
});

test("无令牌拒绝启动 HTTP 服务器", async () => {
  await assert.rejects(
    startHttpServer(httpConfig("")),
    /PAE_MCP_HTTP_TOKEN|令牌/,
  );
});

test("Origin 校验：默认拒绝跨域，白名单来源放行", async () => {
  const denied = await startHttpServer(httpConfig("http-token-3"));
  try {
    const res = await rawRequest(denied.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-3", origin: "https://evil.example",
      },
      body: initializeBody(1),
    });
    assert.equal(res.status, 403);
    assert.equal(res.json.code, "ORIGIN_NOT_ALLOWED");
  } finally {
    await denied.close();
  }

  const allowed = await startHttpServer(httpConfig("http-token-3", {
    allowedOrigins: ["https://allowed.example"],
  }));
  try {
    const res = await rawRequest(allowed.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-3", origin: "https://allowed.example",
      },
      body: initializeBody(1),
    });
    assert.equal(res.status, 200, res.text);
    assert.ok(res.headers.get("mcp-session-id"), "初始化响应带会话头");
    const blocked = await rawRequest(allowed.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-3", origin: "https://other.example",
      },
      body: initializeBody(2),
    });
    assert.equal(blocked.status, 403);
  } finally {
    await allowed.close();
  }
});

test("两个客户端分别配对互不可见；并发请求不串会话", async () => {
  const relay = await startTwoSessionRelay();
  const saved = {
    PAE_MCP_WEB_URL: process.env.PAE_MCP_WEB_URL,
    PAE_MCP_WEB_PAIR_CODE: process.env.PAE_MCP_WEB_PAIR_CODE,
    PAE_MCP_DATA_ROOT: process.env.PAE_MCP_DATA_ROOT,
  };
  process.env.PAE_MCP_WEB_URL = relay.url;
  process.env.PAE_MCP_WEB_PAIR_CODE = "AAAA-1111";
  process.env.PAE_MCP_DATA_ROOT = "";
  const server = await startHttpServer(httpConfig("http-token-4"));
  const url = `http://127.0.0.1:${server.port}/mcp`;
  try {
    const { client: a, transport: ta } = await connectHttp(url, "http-token-4");
    const { client: b, transport: tb } = await connectHttp(url, "http-token-4");
    try {
      const beforePairing = await callTool(a, "get_web_context", {});
      assert.equal(beforePairing.data.status, "not_paired", "旧的进程级配对码不会为 HTTP 会话自动配对");
      const [pairedA, pairedB] = await Promise.all([
        callTool(a, "pair_web_session", { code: "AAAA-1111" }),
        callTool(b, "pair_web_session", { code: "BBBB-2222" }),
      ]);
      assert.equal(pairedA.result.isError, undefined, pairedA.text);
      assert.equal(pairedB.result.isError, undefined, pairedB.text);
      assert.equal(pairedA.data.session_id, "wl-http-a");
      assert.equal(pairedB.data.session_id, "wl-http-b");
      assert.notEqual(pairedA.data.session_id, pairedB.data.session_id);

      const [ctxA, ctxB] = await Promise.all([
        callTool(a, "get_web_context", {}),
        callTool(b, "get_web_context", {}),
      ]);
      assert.equal(ctxA.result.isError, undefined, ctxA.text);
      assert.equal(ctxB.result.isError, undefined, ctxB.text);
      assert.equal(ctxA.data.session_id, "wl-http-a");
      assert.equal(ctxB.data.session_id, "wl-http-b");
      assert.equal(ctxA.data.context.group_name, "网页组A");
      assert.equal(ctxB.data.context.group_name, "网页组B");
      // 双方互相看不到对方的会话与令牌
      assert.equal(ctxA.text.includes("wl-http-b"), false);
      assert.equal(ctxA.text.includes("token-b-secret"), false);
      assert.equal(ctxB.text.includes("wl-http-a"), false);
      assert.equal(ctxB.text.includes("token-a-secret"), false);
    } finally {
      await Promise.all([a.close(), b.close()]);
    }
  } finally {
    await server.close();
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await relay.close();
  }
});

test("会话过期/删除与断线恢复：旧会话 404，重建后可继续", async () => {
  const server = await startHttpServer(httpConfig("http-token-5"));
  const url = `http://127.0.0.1:${server.port}/mcp`;
  const { client, transport } = await connectHttp(url, "http-token-5");
  const sessionId = transport.sessionId;
  assert.ok(sessionId, "客户端持有会话号");
  try {
    const listed = await client.listTools();
    assert.ok(listed.tools.length > 0);
    // 显式终止会话（DELETE）
    await transport.terminateSession();
    await client.close();

    const stale = await rawRequest(server.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-5", "mcp-session-id": sessionId,
      },
      body: { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    });
    assert.equal(stale.status, 404);
    assert.equal(stale.json.code, "SESSION_NOT_FOUND");
  } finally {
    await server.close();
  }

  // 断线恢复抽样：旧服务器已关，新实例不认旧会话；新客户端握手可用
  const fresh = await startHttpServer(httpConfig("http-token-5"));
  try {
    const gone = await rawRequest(fresh.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-5", "mcp-session-id": sessionId,
      },
      body: { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    });
    assert.equal(gone.status, 404);
    assert.equal(gone.json.code, "SESSION_NOT_FOUND");

    const { client: c2, transport: t2 } = await connectHttp(`http://127.0.0.1:${fresh.port}/mcp`, "http-token-5");
    try {
      const tools = await c2.listTools();
      assert.ok(tools.tools.length > 0);
    } finally {
      await c2.close();
    }
  } finally {
    await fresh.close();
  }
});

test("HTTP GET SSE 与 DELETE 抽样：raw initialize 后按 SDK 打开流并显式终止", async () => {
  const server = await startHttpServer(httpConfig("http-token-9"));
  try {
    const init = await rawRequest(server.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-9",
      },
      body: initializeBody(1),
    });
    assert.equal(init.status, 200, init.text);
    const sessionId = init.headers.get("mcp-session-id");
    assert.ok(sessionId, "初始化响应带会话头");

    const sse = await fetch(`http://127.0.0.1:${server.port}/mcp`, {
      method: "GET",
      headers: {
        authorization: "Bearer http-token-9",
        accept: "text/event-stream",
        "mcp-session-id": sessionId,
      },
    });
    assert.equal(sse.status, 200);
    assert.match(String(sse.headers.get("content-type") || ""), /text\/event-stream/);
    await sse.body?.cancel().catch(() => {});

    const del = await rawRequest(server.port, {
      method: "DELETE", path: "/mcp",
      headers: { authorization: "Bearer http-token-9", "mcp-session-id": sessionId },
    });
    assert.ok(del.status >= 200 && del.status < 300, `DELETE 状态 ${del.status}`);
    assert.equal(server.sessions.size, 0, "DELETE 后会话被清理");

    const after = await rawRequest(server.port, {
      headers: {
        "content-type": "application/json", accept: JSON_ACCEPT,
        authorization: "Bearer http-token-9", "mcp-session-id": sessionId,
      },
      body: { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    });
    assert.equal(after.status, 404);
    assert.equal(after.json.code, "SESSION_NOT_FOUND");
  } finally {
    await server.close();
  }
});

test("流式超长请求体：分块发送仍可靠返回顶层 413，不靠断连", async () => {
  const server = await startHttpServer(httpConfig("http-token-10", { bodyLimitBytes: 512 }));
  try {
    const encoder = new TextEncoder();
    let sent = 0;
    const body = new ReadableStream({
      pull(controller) {
        if (sent >= 8192) {
          controller.close();
          return;
        }
        const chunk = encoder.encode("x".repeat(256));
        sent += chunk.length;
        controller.enqueue(chunk);
      },
    });
    const res = await fetch(`http://127.0.0.1:${server.port}/mcp`, {
      method: "POST",
      headers: {
        authorization: "Bearer http-token-10",
        "content-type": "application/json",
        accept: JSON_ACCEPT,
      },
      body,
      duplex: "half",
    });
    assert.equal(res.status, 413);
    const json = await res.json();
    assert.equal(json.code, "PAYLOAD_TOO_LARGE");
    assert.match(json.message, /大小限制/);
    assert.ok(typeof json.requestId === "string" && json.requestId.length > 0);
  } finally {
    await server.close();
  }
});

test("HTTP 外层错误按团队约定返回 code/中文 message/requestId；MCP 协议错误保持 JSON-RPC", async () => {
  const server = await startHttpServer(httpConfig("http-token-6"));
  try {
    const badJson = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT, authorization: "Bearer http-token-6" },
      body: "{not json",
    });
    assert.equal(badJson.status, 400);
    assert.equal(badJson.json.code, "INVALID_JSON");
    assert.match(badJson.json.message, /[\u4e00-\u9fff]/);
    assert.ok(badJson.json.requestId);

    const noInit = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT, authorization: "Bearer http-token-6" },
      body: { jsonrpc: "2.0", id: 3, method: "tools/list", params: {} },
    });
    assert.equal(noInit.status, 400);
    assert.equal(noInit.json.code, "SESSION_REQUIRED");

    const put = await rawRequest(server.port, {
      method: "PUT", path: "/mcp",
      headers: { authorization: "Bearer http-token-6", "content-type": "application/json" },
      body: initializeBody(4),
    });
    assert.equal(put.status, 405);
    assert.equal(put.json.code, "METHOD_NOT_ALLOWED");

    const unknownRoute = await rawRequest(server.port, {
      method: "GET", path: "/nope",
      headers: { authorization: "Bearer http-token-6" },
    });
    assert.equal(unknownRoute.status, 404);
    assert.equal(unknownRoute.json.code, "ROUTE_NOT_FOUND");
  } finally {
    await server.close();
  }
});

test("PAE_MCP_HTTP_AUTH=none：环回绑定免鉴权也能 initialize/list；非环回绑定拒绝启动", async () => {
  const server = await startHttpServer(httpConfig("", { authMode: "none" }));
  try {
    // 无 Authorization 头也能握手
    const init = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT },
      body: initializeBody(1),
    });
    assert.equal(init.json.error, undefined, JSON.stringify(init.json));
    const sessionId = init.headers.get("mcp-session-id");
    assert.ok(sessionId, "无鉴权模式仍返回会话 id");
    const listed = await rawRequest(server.port, {
      headers: { "content-type": "application/json", accept: JSON_ACCEPT, "mcp-session-id": sessionId },
      body: { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    });
    assert.equal(listed.json.error, undefined, JSON.stringify(listed.json).slice(0, 300));
    assert.ok(listed.json.result.tools.length >= 30);

    // 非环回 + 无鉴权：拒绝启动
    await assert.rejects(
      startHttpServer(httpConfig("", { authMode: "none", host: "0.0.0.0" })),
      /环回|loopback/i,
    );
  } finally {
    await server.close();
  }
});
