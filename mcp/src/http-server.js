/**
 * http-server.js — 本地数据桥的内部 HTTP/工作台服务。
 *
 * 用户对外只连接云端 pae-gateway；数据桥在本机回环地址启动本服务读取数据并运行分析。
 * 保留 HTTP 会话、Origin 与请求体边界用于本地测试和内部调用，不提供独立对公部署入口。
 */
import http from "node:http";
import fs from "node:fs/promises";
import { workbenchRequest } from "./workbench-http.js";
import crypto from "node:crypto";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { createServer as createMcpServer } from "./server.js";
import { httpConfig, validateHttpConfig, validateStartupConfig } from "./config.js";
import { clearWebLinkSession, newWebLinkContext, runWithWebLinkContext } from "./lib/web-link.js";
import { updateWorkbenchContext } from "./lib/workbench-context.js";
import { proxyPrimary } from "./primary-proxy.js";
import { localGroupRequest } from "./local-group-api.js";
import { listReferenceRoots } from "./reference-roots.js";
import { pickReferenceDirectory } from "./lib/directory-picker.js";

const NAME = "pae-local-data-plane";
export const PROTOCOL_PATH = "/mcp";
export const HEALTH_PATH = "/healthz";

function logLine(requestId, code, status) {
  process.stderr.write(`${NAME} request_id=${requestId} code=${code} status=${status}\n`);
}

function sendEnvelope(res, status, code, message, requestId) {
  if (res.headersSent) return;
  // 团队约定：HTTP 外层错误恰为顶层 { code, message, requestId }
  const body = JSON.stringify({ code, message, requestId });
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body),
    "x-request-id": requestId,
  });
  res.end(body);
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body),
  });
  res.end(body);
}

function parseBearer(header) {
  if (typeof header !== "string") return "";
  const match = /^Bearer\s+(.+)$/i.exec(header.trim());
  return match ? match[1].trim() : "";
}

/** 恒时比较：长度不同直接拒绝（不泄漏内容），同长走 timingSafeEqual。 */
function safeEqual(left, right) {
  const a = Buffer.from(String(left), "utf8");
  const b = Buffer.from(String(right), "utf8");
  if (a.length === 0 || a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function originAllowed(origin, allowedOrigins) {
  if (!origin || !String(origin).trim()) return true; // 非浏览器客户端（CLI/桌面）不发 Origin
  return allowedOrigins.includes(String(origin).trim());
}

function localSameOrigin(req) {
  const host = String(req.headers.host || "");
  if (!/^(127\.0\.0\.1|localhost|\[::1\])(?::\d+)?$/i.test(host)) return false;
  const origin = req.headers.origin;
  return !origin || origin === "http://" + host;
}

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    const tooLargeError = () => {
      const error = new Error("payload_too_large");
      error.code = "payload_too_large";
      return error;
    };
    const declared = Number(req.headers["content-length"]);
    if (Number.isFinite(declared) && declared > limit) {
      req.resume(); // 不读也不缓存，保持连接可写以便可靠返回 413
      reject(tooLargeError());
      return;
    }
    const chunks = [];
    let size = 0;
    let done = false;
    const finish = (error, value) => {
      if (done) return;
      done = true;
      if (error) reject(error);
      else resolve(value);
    };
    req.on("data", (chunk) => {
      if (done) return;
      size += chunk.length;
      if (size > limit) {
        req.pause();
        finish(tooLargeError());
        req.resume(); // 有界：停止缓存、继续排空请求体，保证 413 能送达而非断连
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => finish(null, Buffer.concat(chunks)));
    req.on("error", (error) => finish(error));
  });
}

export async function createHttpServer(overrides = {}) {
  const config = httpConfig(overrides);
  validateHttpConfig(config);
  validateStartupConfig();

  /** @type {Map<string, {id: string|null, transport: *, webLink: {activeSession: *, pairing: *}, lastActive: number}>} */
  const sessions = new Map();
  const startedAt = Date.now();

  async function closeRecord(record) {
    if (!record) return;
    try {
      runWithWebLinkContext(record.webLink, () => clearWebLinkSession());
    } catch { /* 忽略清理异常 */ }
    try {
      await record.transport.close();
    } catch { /* 忽略关闭异常 */ }
    try {
      if (record.server) await record.server.close();
    } catch { /* 忽略关闭异常 */ }
    if (record.id) sessions.delete(record.id);
  }

  async function handlePost(req, res, requestId) {
    const contentType = String(req.headers["content-type"] || "");
    if (contentType && !/^application\/json\b/i.test(contentType)) {
      logLine(requestId, "UNSUPPORTED_MEDIA_TYPE", 415);
      sendEnvelope(res, 415, "UNSUPPORTED_MEDIA_TYPE", "请求体必须是 application/json", requestId);
      return;
    }
    let raw;
    try {
      raw = await readBody(req, config.bodyLimitBytes);
    } catch (error) {
      if (error && error.code === "payload_too_large") {
        logLine(requestId, "PAYLOAD_TOO_LARGE", 413);
        sendEnvelope(res, 413, "PAYLOAD_TOO_LARGE", "请求体超过大小限制", requestId);
      } else {
        logLine(requestId, "REQUEST_ABORTED", 400);
        sendEnvelope(res, 400, "REQUEST_ABORTED", "请求被中断或读取失败，请重试", requestId);
      }
      return;
    }
    let parsed = null;
    if (raw.length) {
      try {
        parsed = JSON.parse(raw.toString("utf8"));
      } catch {
        logLine(requestId, "INVALID_JSON", 400);
        sendEnvelope(res, 400, "INVALID_JSON", "请求体不是合法 JSON", requestId);
        return;
      }
    }
    if (parsed === null || parsed === undefined) {
      logLine(requestId, "INVALID_JSON", 400);
      sendEnvelope(res, 400, "INVALID_JSON", "请求体不能为空", requestId);
      return;
    }

    const sessionId = String(req.headers["mcp-session-id"] || "").trim();
    if (sessionId) {
      const record = sessions.get(sessionId);
      if (!record) {
        logLine(requestId, "SESSION_NOT_FOUND", 404);
        sendEnvelope(res, 404, "SESSION_NOT_FOUND", "MCP 会话不存在或已过期；请重新 initialize（断线/重启后需重新配对）", requestId);
        return;
      }
      record.lastActive = Date.now();
      await runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res, parsed));
      return;
    }

    // 新会话：必须先 initialize
    const method = Array.isArray(parsed) ? null : parsed && typeof parsed === "object" ? parsed.method : null;
    if (method !== "initialize") {
      logLine(requestId, "SESSION_REQUIRED", 400);
      sendEnvelope(res, 400, "SESSION_REQUIRED", "新会话必须先发送 initialize 请求", requestId);
      return;
    }
    if (sessions.size >= config.maxSessions) {
      logLine(requestId, "TOO_MANY_SESSIONS", 429);
      sendEnvelope(res, 429, "TOO_MANY_SESSIONS", "MCP 会话数量已达上限，请关闭不用的客户端后重试", requestId);
      return;
    }

    const record = {
      id: null,
      transport: null,
      server: null,
      webLink: newWebLinkContext(),
      lastActive: Date.now(),
    };
    record.transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: () => crypto.randomUUID(),
      onsessioninitialized: async (sid) => {
        record.id = sid;
        record.lastActive = Date.now();
        sessions.set(sid, record);
      },
      onsessionclosed: async (sid) => {
        const rec = sessions.get(sid);
        if (rec) {
          try {
            runWithWebLinkContext(rec.webLink, () => clearWebLinkSession());
          } catch { /* 忽略 */ }
          sessions.delete(sid);
        }
      },
      enableJsonResponse: true,
      keepAliveMs: 15000,
      maxRequestBodySize: config.bodyLimitBytes,
    });
    record.transport.onclose = () => {
      if (record.id) sessions.delete(record.id);
    };
    // SDK 1.32.2 的 Server 单连接限制：每个 HTTP 会话一个独立 Server 实例
    const base = process.env.PAE_MCP_PUBLIC_URL || "http://" + (config.host === "0.0.0.0" ? "127.0.0.1" : config.host) + ":" + port;
    record.server = createMcpServer(base.replace(/\/$/, "") + (config.primaryFrontendUrl ? "/" : "/workbench"));
    await record.server.connect(record.transport);
    await runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res, parsed));
  }

  async function handleGetDelete(req, res, requestId) {
    const sessionId = String(req.headers["mcp-session-id"] || "").trim();
    if (!sessionId) {
      logLine(requestId, "SESSION_REQUIRED", 400);
      sendEnvelope(res, 400, "SESSION_REQUIRED", "缺少 Mcp-Session-Id 请求头", requestId);
      return;
    }
    const record = sessions.get(sessionId);
    if (!record) {
      logLine(requestId, "SESSION_NOT_FOUND", 404);
      sendEnvelope(res, 404, "SESSION_NOT_FOUND", "MCP 会话不存在或已过期；请重新 initialize（断线/重启后需重新配对）", requestId);
      return;
    }
    record.lastActive = Date.now();
    await runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res));
  }

  async function handle(req, res, requestId) {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    if (url.pathname === HEALTH_PATH && req.method === "GET") {
      sendJson(res, 200, {
        ok: true,
        status: "ok",
        sessions: sessions.size,
        uptime_s: Math.floor((Date.now() - startedAt) / 1000),
        endpoint: config.mcpEnabled === false ? null : PROTOCOL_PATH,
      });
      return;
    }
    if (url.pathname === "/local-api/health" && req.method === "GET") {
      return sendJson(res, 200, {
        ok: true,
        primary_frontend: config.primaryFrontendUrl || null,
        groups_api: 1,
      });
    }
    if (url.pathname === "/local-api/page-bridge.js" && req.method === "GET") {
      if (!localSameOrigin(req)) return sendJson(res, 403, { ok: false, message: "请从本机页面访问" });
      const script = await fs.readFile(new URL("../runtime/local-page-bridge.js", import.meta.url), "utf8");
      res.writeHead(200, {
        "content-type": "application/javascript; charset=utf-8",
        "cache-control": "no-store",
        "content-length": Buffer.byteLength(script),
      });
      return res.end(script);
    }
    if (url.pathname === "/local-api/reference-roots" && req.method === "GET") {
      if (!localSameOrigin(req)) return sendJson(res, 403, { ok: false, message: "请从本机同源页面访问" });
      try {
        return sendJson(res, 200, { ok: true, roots: await listReferenceRoots() });
      } catch (error) {
        return sendJson(res, 400, { ok: false, message: error.message || "读取授权根目录失败" });
      }
    }
    if (url.pathname === "/local-api/context" && req.method === "POST") {
      if (!localSameOrigin(req)) return sendJson(res, 403, { ok: false, message: "请从本机页面访问" });
      try {
        const snapshot = JSON.parse((await readBody(req, 16 * 1024)).toString("utf8"));
        return sendJson(res, 200, updateWorkbenchContext(snapshot));
      } catch {
        return sendJson(res, 400, { ok: false, message: "页面上下文格式不合法" });
      }
    }
    if (url.pathname === "/local-api/groups" || url.pathname.startsWith("/local-api/groups/")) {
      if (!localSameOrigin(req)) return sendJson(res, 403, { ok: false, message: "请从本机同源页面访问" });
      return localGroupRequest(req, res, url, {
        sendJson,
        readBody,
        pickDirectory: typeof config.directoryPicker === "function"
          ? config.directoryPicker
          : pickReferenceDirectory,
      });
    }
    if (url.pathname === "/workbench" || url.pathname.startsWith("/workbench/")) {
      if (url.pathname === "/workbench/upload") req.setTimeout(120000);
      const authorized = config.authMode === "none"
        || safeEqual(parseBearer(req.headers.authorization), config.token);
      return workbenchRequest(req, res, url, { config, authorized, readBody, sendJson });
    }
    if (config.primaryFrontendUrl && url.pathname !== PROTOCOL_PATH) {
      return proxyPrimary(req, res, config.primaryFrontendUrl);
    }
    if (url.pathname !== PROTOCOL_PATH) {
      logLine(requestId, "ROUTE_NOT_FOUND", 404);
      sendEnvelope(res, 404, "ROUTE_NOT_FOUND", "未找到该路由；MCP 端点为 /mcp，健康检查为 /healthz", requestId);
      return;
    }
    if (config.mcpEnabled === false) {
      logLine(requestId, "ROUTE_NOT_FOUND", 404);
      sendEnvelope(res, 404, "ROUTE_NOT_FOUND", "本地数据桥不提供 MCP 接口；请连接云端 MCP 网关", requestId);
      return;
    }
    if (!originAllowed(req.headers.origin, config.allowedOrigins)) {
      logLine(requestId, "ORIGIN_NOT_ALLOWED", 403);
      sendEnvelope(res, 403, "ORIGIN_NOT_ALLOWED", "浏览器跨域请求默认拒绝；如确需浏览器接入，请配置明确的来源白名单", requestId);
      return;
    }
    if (config.authMode === "bearer" && !safeEqual(parseBearer(req.headers.authorization), config.token)) {
      logLine(requestId, "UNAUTHORIZED", 401);
      sendEnvelope(res, 401, "UNAUTHORIZED", "需要有效的 Bearer 令牌；请携带 Authorization: Bearer <token>", requestId);
      return;
    }
    if (req.method === "POST") {
      await handlePost(req, res, requestId);
      return;
    }
    if (req.method === "GET" || req.method === "DELETE") {
      await handleGetDelete(req, res, requestId);
      return;
    }
    logLine(requestId, "METHOD_NOT_ALLOWED", 405);
    sendEnvelope(res, 405, "METHOD_NOT_ALLOWED", "该 MCP 端点只支持 GET / POST / DELETE", requestId);
  }

  const server = http.createServer((req, res) => {
    const requestId = crypto.randomUUID().replace(/-/g, "").slice(0, 12);
    handle(req, res, requestId).catch(() => {
      logLine(requestId, "INTERNAL", 500);
      sendEnvelope(res, 500, "INTERNAL", "服务器内部错误，请稍后重试", requestId);
    });
  });
  server.requestTimeout = 30_000;
  server.headersTimeout = 20_000;
  server.keepAliveTimeout = 5_000;
  server.timeout = 0; // 不因空闲掐断 SSE GET 流

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(config.port, config.host, resolve);
  });
  const address = server.address();
  const port = address && typeof address === "object" ? address.port : config.port;

  // 闲置会话清理：内存配对单副本，断线/重启后旧会话失效需重连重新配对
  const sweeper = setInterval(() => {
    const now = Date.now();
    for (const [sid, record] of sessions) {
      if (now - record.lastActive > config.sessionIdleMs) {
        sessions.delete(sid);
        process.stderr.write(`${NAME} request_id=- code=SESSION_IDLE_EVICTED status=200\n`);
        runWithWebLinkContext(record.webLink, () => clearWebLinkSession());
        record.transport.close().catch(() => {});
      }
    }
  }, Math.max(1000, Math.min(60_000, Math.floor(config.sessionIdleMs / 2))));
  sweeper.unref();

  return {
    server,
    sessions,
    port,
    url: `http://${config.host}:${port}${PROTOCOL_PATH}`,
    config,
    async close() {
      clearInterval(sweeper);
      for (const record of sessions.values()) await closeRecord(record);
      sessions.clear();
      await new Promise((resolve) => server.close(resolve));
      server.closeAllConnections?.();
    },
  };
}

export async function startHttpServer(overrides = {}) {
  return createHttpServer(overrides);
}
