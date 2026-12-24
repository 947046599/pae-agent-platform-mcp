import test from "node:test";
import assert from "node:assert/strict";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { startHttpServer } from "../src/http-server.js";

const TOKEN = "workbench-ticket-test-token";

function config() {
  return {
    host: "127.0.0.1",
    port: 0,
    token: TOKEN,
    allowedOrigins: [],
    maxSessions: 8,
    sessionIdleMs: 60_000,
    bodyLimitBytes: 1024 * 1024,
  };
}

async function connectMcp(port) {
  const transport = new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${port}/mcp`), {
    requestInit: { headers: { Authorization: `Bearer ${TOKEN}` } },
  });
  const client = new Client({ name: "workbench-auth-test", version: "1.0.0" });
  await client.connect(transport);
  return { client, transport };
}

function ticketFrom(url) {
  const parsed = new URL(url);
  assert.equal(parsed.pathname, "/workbench");
  assert.equal(parsed.search, "");
  return new URLSearchParams(parsed.hash.slice(1)).get("ticket");
}

async function exchange(port, ticket) {
  return fetch(`http://127.0.0.1:${port}/workbench/session`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ ticket }),
  });
}

test("MCP 自动生成工作台票据，网页换 HttpOnly Cookie 后无需再输入令牌", async (t) => {
  let server = await startHttpServer(config());
  t.after(async () => { if (server) await server.close(); });

  const { client } = await connectMcp(server.port);
  const called = await client.callTool({ name: "get_workbench", arguments: {} });
  const accessUrl = called.structuredContent.url;
  assert.equal(called.structuredContent.base_url, `http://127.0.0.1:${server.port}/workbench`);
  const ticket = ticketFrom(accessUrl);
  assert.match(ticket, /^[A-Za-z0-9_-]{40,}$/);
  assert.equal(accessUrl.includes(TOKEN), false, "工作台链接不能暴露长期 Bearer Token");

  const denied = await fetch(`http://127.0.0.1:${server.port}/workbench/state`);
  assert.equal(denied.status, 401);

  const exchanged = await exchange(server.port, ticket);
  assert.equal(exchanged.status, 200, await exchanged.clone().text());
  const setCookie = exchanged.headers.get("set-cookie") || "";
  assert.match(setCookie, /^pae_workbench_session=[A-Za-z0-9._-]+;/);
  assert.match(setCookie, /HttpOnly/i);
  assert.match(setCookie, /SameSite=Strict/i);
  assert.match(setCookie, /Path=\/workbench/i);
  assert.equal(setCookie.includes(TOKEN), false, "Cookie 不能保存长期 Bearer Token");
  const cookie = setCookie.split(";")[0];

  const state = await fetch(`http://127.0.0.1:${server.port}/workbench/state`, {
    headers: { cookie },
  });
  assert.equal(state.status, 200);
  assert.equal((await state.json()).ok, true);

  const replay = await exchange(server.port, ticket);
  assert.equal(replay.status, 401, "一次性票据不能重复使用");

  const tampered = await fetch(`http://127.0.0.1:${server.port}/workbench/state`, {
    headers: { cookie: cookie.slice(0, -1) + (cookie.endsWith("A") ? "B" : "A") },
  });
  assert.equal(tampered.status, 401);

  const mcpWithCookie = await fetch(`http://127.0.0.1:${server.port}/mcp`, {
    method: "POST",
    headers: {
      cookie,
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
    },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "cookie-scope-test", version: "1.0.0" },
      },
    }),
  });
  assert.equal(mcpWithCookie.status, 401, "工作台 Cookie 不能访问 MCP 协议入口");

  await server.close();
  server = await startHttpServer(config());
  const afterRestart = await fetch(`http://127.0.0.1:${server.port}/workbench/state`, {
    headers: { cookie },
  });
  assert.equal(afterRestart.status, 200, "服务重启后签名会话仍有效");
});

test("工作台网页自动消费链接中的票据，并从地址栏移除票据", async () => {
  const server = await startHttpServer(config());
  try {
    const html = await (await fetch(`http://127.0.0.1:${server.port}/workbench`)).text();
    assert.match(html, /URLSearchParams\(location\.hash/);
    assert.match(html, /fetch\(base\+"\/session"/);
    assert.match(html, /credentials:"same-origin"/);
    assert.match(html, /history\.replaceState/);
  } finally {
    await server.close();
  }
});
