/**
 * http-server.js — PAE MCP 的正式远程 Streamable HTTP /mcp 服务器。
 *
 * 使用仓库已锁定的 @modelcontextprotocol/sdk 1.32.2（StreamableHTTPServerTransport），
 * 无新增依赖；/mcp 为唯一 MCP 入口。要点：
 * - 每个 HTTP 会话（initialize 建立）持有独立的 web-link 配对上下文（AsyncLocalStorage），
 *   多客户端各自配对互不串号。
 * - 强制 Bearer 鉴权（无令牌拒绝启动、恒时比较、覆盖协议所有操作），Origin 跨域默认拒绝。
 * - 内存配对为单副本：断线 / 重启后旧会话即失效，需重新 initialize 并重新配对。
 * - HTTP 外层错误按团队约定 { ok:false, error:{ code(大写), message(中文), requestId } }；
 *   MCP 协议内部错误保持标准 JSON-RPC。只结构化记录 requestId + code，不记录请求体与密钥。
 */
import http from "node:http";
import { workbenchRequest } from "./workbench-http.js";
import crypto from "node:crypto";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { createServer as createMcpServer } from "./server.js";
import { httpConfig, validateHttpConfig, validateStartupConfig } from "./config.js";
import { clearWebLinkSession, newWebLinkContext, runWithWebLinkContext } from "./lib/web-link.js";
import { createWorkbenchAuth, workbenchScope as scopeForToken } from "./workbench-auth.js";

const NAME = "pae-mcp-http";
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

function sendJson(res, status, payload, extraHeaders = {}) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body),
    ...extraHeaders,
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
  const workbenchAuth = createWorkbenchAuth({ secret: config.token || crypto.randomBytes(32).toString("hex") });
  const workbenchScope = scopeForToken(config.authMode === "bearer" ? config.token : "");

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
    const workbenchUrl = base.replace(/\/$/, "") + "/workbench";
    record.server = createMcpServer(workbenchUrl, {
      makeWorkbenchUrl: config.authMode === "none"
        ? () => workbenchUrl
        : () => workbenchAuth.ticketUrl(workbenchUrl, workbenchScope),
    });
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
        endpoint: PROTOCOL_PATH,
      });
      return;
    }
    if (url.pathname === "/workbench" || url.pathname.startsWith("/workbench/")) {
      if (url.pathname === "/workbench/upload") req.setTimeout(120000);
      const authorized = config.authMode === "none"
        || safeEqual(parseBearer(req.headers.authorization), config.token)
        || workbenchAuth.sessionFromRequest(req, workbenchScope);
      return workbenchRequest(req, res, url, {
        config,
        authorized,
        workbenchAuth,
        workbenchScope,
        readBody,
        sendJson,
      });
    }
    if (url.pathname !== PROTOCOL_PATH) {
      logLine(requestId, "ROUTE_NOT_FOUND", 404);
      sendEnvelope(res, 404, "ROUTE_NOT_FOUND", "未找到该路由；MCP 端点为 /mcp，健康检查为 /healthz", requestId);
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
