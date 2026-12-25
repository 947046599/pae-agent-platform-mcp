import http from "node:http";
import crypto from "node:crypto";
import fsp from "node:fs/promises";
import path from "node:path";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { ErrorCode, McpError } from "@modelcontextprotocol/sdk/types.js";
import {
  channelIdValid,
  channelSecretMatches,
  hashChannelSecret,
  isPublicTool,
  isRelayedResource,
  newChannelCredential,
} from "./bridge-protocol.js";
import { ToolError, safeErrorMessage } from "./errors.js";
import {
  clearWebLinkSession,
  getWebLinkContextSnapshot,
  newWebLinkContext,
  runWithWebLinkContext,
} from "./lib/web-link.js";
import { callTool, createServer as createMcpServer } from "./server.js";

const BODY_LIMIT = 2 * 1024 * 1024;

function jsonResponse(res, status, payload) {
  if (res.headersSent) return;
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body),
  });
  res.end(body);
}

async function readBody(req, limit = BODY_LIMIT) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new ToolError("payload_too_large", "请求体超过大小限制");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

async function readJson(req, limit) {
  const raw = await readBody(req, limit);
  if (!raw.length) return {};
  try {
    const parsed = JSON.parse(raw.toString("utf8"));
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    throw new ToolError("invalid_json", "请求体不是合法 JSON");
  }
}

function bridgeAuth(req, channel) {
  return channelSecretMatches(channel.secretHash, req.headers["x-pae-bridge-secret"]);
}

function closeWaiter(waiter) {
  clearTimeout(waiter.timer);
}

export async function createGatewayServer(options = {}) {
  const host = options.host || "127.0.0.1";
  const configuredPort = options.port ?? 8787;
  const stateFile = options.stateFile || null;
  const pollTimeoutMs = options.pollTimeoutMs ?? 25_000;
  const callTimeoutMs = options.callTimeoutMs ?? 120_000;
  const channels = new Map();
  const sessions = new Map();
  let port = configuredPort;

  if (stateFile) {
    try {
      const saved = JSON.parse(await fsp.readFile(stateFile, "utf8"));
      for (const item of Array.isArray(saved.channels) ? saved.channels : []) {
        if (!channelIdValid(item.channelId) || typeof item.secretHash !== "string") continue;
        channels.set(item.channelId, {
          ...item,
          bridgeName: String(item.bridgeName || item.agentName || "PAE Bridge"),
          waiters: [],
          queue: [],
          jobs: new Map(),
          lastSeen: 0,
        });
      }
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }

  async function saveState() {
    if (!stateFile) return;
    await fsp.mkdir(path.dirname(stateFile), { recursive: true });
    const temporary = stateFile + ".pending-" + crypto.randomUUID();
    const payload = {
      version: 1,
      channels: [...channels.values()].map((channel) => ({
        channelId: channel.channelId,
        secretHash: channel.secretHash,
        bridgeName: channel.bridgeName,
        workbenchUrl: channel.workbenchUrl,
        createdAt: channel.createdAt,
        updatedAt: channel.updatedAt,
      })),
    };
    await fsp.writeFile(temporary, JSON.stringify(payload, null, 2), { mode: 0o600 });
    await fsp.rename(temporary, stateFile);
  }

  async function registerBridge(body) {
    let channel;
    const requestedDeviceId = String(body.deviceId || body.channelId || "");
    if (requestedDeviceId) {
      if (!channelIdValid(requestedDeviceId)) throw new ToolError("invalid_channel", "设备标识不合法");
      channel = channels.get(requestedDeviceId);
      if (!channel || !channelSecretMatches(channel.secretHash, body.secret)) {
        throw new ToolError("invalid_channel_credentials", "本地数据桥凭证无效");
      }
      channel.bridgeName = String(body.bridgeName || channel.bridgeName || "PAE Bridge").slice(0, 80);
      channel.workbenchUrl = String(body.workbenchUrl || channel.workbenchUrl || "");
      channel.updatedAt = new Date().toISOString();
      await saveState();
      return { channel, secret: body.secret };
    }
    const credential = newChannelCredential();
    channel = {
      channelId: credential.channelId,
      secretHash: hashChannelSecret(credential.secret),
      bridgeName: String(body.bridgeName || "PAE Bridge").slice(0, 80),
      workbenchUrl: String(body.workbenchUrl || ""),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      waiters: [],
      queue: [],
      jobs: new Map(),
      lastSeen: 0,
    };
    channels.set(channel.channelId, channel);
    await saveState();
    return { channel, secret: credential.secret };
  }

  function flushChannel(channel) {
    while (channel.waiters.length && channel.queue.length) {
      const waiter = channel.waiters.shift();
      const job = channel.queue.shift();
      closeWaiter(waiter);
      jsonResponse(waiter.res, 200, job);
    }
  }

  function queueJob(channel, job, timeoutMs) {
    return new Promise((resolve, reject) => {
      const record = { ...job, resolve, timer: null };
      record.timer = setTimeout(() => {
        channel.jobs.delete(record.id);
        const index = channel.queue.findIndex((item) => item.id === record.id);
        if (index >= 0) channel.queue.splice(index, 1);
        reject(new ToolError("bridge_timeout", "本地数据桥未在等待时间内返回结果"));
      }, timeoutMs);
      channel.jobs.set(record.id, record);
      channel.queue.push({ ...job });
      flushChannel(channel);
    });
  }

  function bridgeOnline(channel) {
    return channel.waiters.length > 0 || Date.now() - channel.lastSeen <= pollTimeoutMs * 2;
  }

  function publicBaseFor(req) {
    if (options.publicUrl) return String(options.publicUrl).replace(/\/+$/, "");
    const proto = String(req.headers["x-forwarded-proto"] || "").split(",")[0].trim().toLowerCase()
      || (req.socket?.encrypted ? "https" : "http");
    const hostHeader = String(req.headers.host || `${host}:${port}`);
    return `${proto}://${hostHeader}`;
  }

  async function dispatchTool(channelId, name, args) {
    const channel = channels.get(channelId);
    if (!channel) return { isError: true, result: { ok: false, error: { code: "unknown_channel", message: "通道不存在" } } };
    if (!bridgeOnline(channel)) {
      return { isError: true, result: { ok: false, error: { code: "bridge_offline", message: "该用户的本地数据桥当前不在线" } } };
    }
    try {
      const webLink = getWebLinkContextSnapshot();
      return await queueJob(channel, {
        id: crypto.randomUUID(),
        kind: "tool",
        name,
        args: args && typeof args === "object" ? args : {},
        ...((webLink.webUrl || webLink.activeSession) ? { webLink } : {}),
      }, callTimeoutMs);
    } catch (error) {
      return { isError: true, result: { ok: false, error: { code: error.code || "bridge_error", message: safeErrorMessage(error) } } };
    }
  }

  async function dispatchResource(channelId, uri) {
    const channel = channels.get(channelId);
    if (!channel) throw new McpError(ErrorCode.InvalidParams, "通道不存在");
    if (!bridgeOnline(channel)) throw new McpError(ErrorCode.InternalError, "该用户的本地数据桥当前不在线");
    try {
      const value = await queueJob(channel, {
        id: crypto.randomUUID(),
        kind: "resource",
        uri,
      }, callTimeoutMs);
      if (!value.ok) throw new Error(value.error?.message || "本地资源读取失败");
      return value.value;
    } catch (error) {
      throw new McpError(ErrorCode.InvalidParams, safeErrorMessage(error));
    }
  }

  async function bridgePoll(req, res, channelId) {
    const channel = channels.get(channelId);
    if (!channel || !bridgeAuth(req, channel)) return jsonResponse(res, 401, { ok: false, message: "数据桥凭证无效" });
    channel.lastSeen = Date.now();
    if (channel.queue.length) return jsonResponse(res, 200, channel.queue.shift());
    const waiter = { res, timer: null };
    channel.waiters.push(waiter);
    waiter.timer = setTimeout(() => {
      const index = channel.waiters.indexOf(waiter);
      if (index >= 0) channel.waiters.splice(index, 1);
      if (!res.writableEnded) res.writeHead(204).end();
    }, pollTimeoutMs);
    req.once("close", () => {
      closeWaiter(waiter);
      const index = channel.waiters.indexOf(waiter);
      if (index >= 0) channel.waiters.splice(index, 1);
    });
    flushChannel(channel);
  }

  async function bridgeResult(req, res, channelId) {
    const channel = channels.get(channelId);
    if (!channel || !bridgeAuth(req, channel)) return jsonResponse(res, 401, { ok: false, message: "数据桥凭证无效" });
    let body;
    try {
      body = await readJson(req, 64 * 1024 * 1024);
    } catch (error) {
      return jsonResponse(res, 400, { ok: false, message: safeErrorMessage(error) });
    }
    const job = channel.jobs.get(body.id);
    if (!job) return jsonResponse(res, 404, { ok: false, message: "任务不存在或已过期" });
    channel.jobs.delete(body.id);
    clearTimeout(job.timer);
    job.resolve(body.value);
    return jsonResponse(res, 200, { ok: true });
  }

  function gatewayOptions(channelId, channel) {
    return {
      workbenchUrl: channel.workbenchUrl || undefined,
      executeTool: (name, args) => isPublicTool(name) ? callTool(name, args) : dispatchTool(channelId, name, args),
      readResource: (uri) => isRelayedResource(uri) ? dispatchResource(channelId, uri) : null,
    };
  }

  async function handleMcp(req, res, deviceId) {
    if (!deviceId) return jsonResponse(res, 401, { ok: false, message: "缺少 X-PAE-Device 请求头" });
    const channel = channels.get(deviceId);
    if (!channel) return jsonResponse(res, 401, { ok: false, message: "设备身份无效" });
    let parsed = null;
    if (req.method === "POST") {
      try {
        const raw = await readBody(req);
        parsed = raw.length ? JSON.parse(raw.toString("utf8")) : null;
      } catch (error) {
        return jsonResponse(res, 400, { ok: false, message: safeErrorMessage(error) });
      }
      if (!parsed || typeof parsed !== "object") return jsonResponse(res, 400, { ok: false, message: "请求体不能为空" });
      const sessionId = String(req.headers["mcp-session-id"] || "").trim();
      if (sessionId) {
        const record = sessions.get(sessionId);
        if (!record || record.channelId !== deviceId) return jsonResponse(res, 404, { ok: false, message: "MCP 会话不存在或已过期" });
        return runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res, parsed));
      }
      if (parsed.method !== "initialize") return jsonResponse(res, 400, { ok: false, message: "新会话必须先 initialize" });
      const record = {
        id: null,
        channelId: deviceId,
        webLink: newWebLinkContext(),
        transport: null,
        server: null,
      };
      record.transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: () => crypto.randomUUID(),
        onsessioninitialized: (sid) => {
          record.id = sid;
          sessions.set(sid, record);
        },
        onsessionclosed: (sid) => {
          sessions.delete(sid);
        },
        enableJsonResponse: true,
        keepAliveMs: 15000,
        maxRequestBodySize: BODY_LIMIT,
      });
      record.transport.onclose = () => {
        if (record.id) sessions.delete(record.id);
      };
      record.server = createMcpServer(channel.workbenchUrl, {
        ...gatewayOptions(deviceId, channel),
        resolveWorkbenchUrl: () => channel.workbenchUrl,
      });
      await record.server.connect(record.transport);
      return runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res, parsed));
    }
    const sessionId = String(req.headers["mcp-session-id"] || "").trim();
    const record = sessions.get(sessionId);
    if (!record || record.channelId !== deviceId) return jsonResponse(res, 404, { ok: false, message: "MCP 会话不存在或已过期" });
    return runWithWebLinkContext(record.webLink, () => record.transport.handleRequest(req, res));
  }

  async function handle(req, res) {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    if (url.pathname === "/healthz" && req.method === "GET") {
      return jsonResponse(res, 200, {
        ok: true,
        status: "ok",
        channels: channels.size,
        onlineBridges: [...channels.values()].filter(bridgeOnline).length,
        sessions: sessions.size,
      });
    }
    if (url.pathname === "/bridge/register" && req.method === "POST") {
      try {
        const body = await readJson(req, 64 * 1024);
        const { channel, secret } = await registerBridge(body);
        const publicBase = publicBaseFor(req);
        return jsonResponse(res, 200, {
          ok: true,
          deviceId: channel.channelId,
          secret,
          mcpUrl: `${publicBase}/mcp`,
          headers: { "X-PAE-Device": channel.channelId },
        });
      } catch (error) {
        return jsonResponse(res, error.code === "invalid_channel_credentials" ? 401 : 400, {
          ok: false,
          code: error.code || "register_failed",
          message: safeErrorMessage(error),
        });
      }
    }
    const bridgeMatch = /^\/bridge\/([^/]+)\/(poll|result)$/.exec(url.pathname);
    if (bridgeMatch) {
      if (bridgeMatch[2] === "poll" && req.method === "GET") return bridgePoll(req, res, bridgeMatch[1]);
      if (bridgeMatch[2] === "result" && req.method === "POST") return bridgeResult(req, res, bridgeMatch[1]);
    }
    if (url.pathname === "/mcp" && ["GET", "POST", "DELETE"].includes(req.method)) {
      return handleMcp(req, res, String(req.headers["x-pae-device"] || "").trim());
    }
    return jsonResponse(res, 404, { ok: false, code: "route_not_found", message: "未找到该路由" });
  }

  const server = http.createServer((req, res) => {
    handle(req, res).catch(() => {
      jsonResponse(res, 500, { ok: false, code: "internal_error", message: "网关内部错误" });
    });
  });
  server.requestTimeout = 0;
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(configuredPort, host, resolve);
  });
  const address = server.address();
  port = address && typeof address === "object" ? address.port : configuredPort;
  const baseUrl = String(options.publicUrl || `http://${host}:${port}`).replace(/\/+$/, "");

  return {
    server,
    channels,
    sessions,
    port,
    baseUrl,
    async close() {
      for (const channel of channels.values()) {
        for (const waiter of channel.waiters) {
          closeWaiter(waiter);
          if (!waiter.res.writableEnded) waiter.res.writeHead(503).end();
        }
        channel.waiters.length = 0;
      }
      for (const record of sessions.values()) {
        try {
          runWithWebLinkContext(record.webLink, () => clearWebLinkSession());
          await record.transport.close();
          await record.server.close();
        } catch {
          // 会话已关闭时忽略清理错误
        }
      }
      sessions.clear();
      await new Promise((resolve) => server.close(resolve));
      server.closeAllConnections?.();
    },
  };
}
