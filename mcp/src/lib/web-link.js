import { realpath } from "node:fs/promises";
import { AsyncLocalStorage } from "node:async_hooks";
import { webLinkConfig } from "../config.js";
import { ToolError } from "../errors.js";
import { dataRoot, readRootMarker } from "../groups.js";

const PREFIX = "/api/v1/web-link";
const REQUEST_TIMEOUT_MS = 8000;

/* 会话上下文：每个 MCP 会话（Streamable HTTP 的 initialize 会话）各自持有
 * { activeSession, pairing }，互不串号（多客户端各自配对）；无会话上下文时回退进程内全局单例。 */
const GLOBAL_CONTEXT = { activeSession: null, pairing: null };
const webLinkStorage = new AsyncLocalStorage();

function webLinkCtx() {
  return webLinkStorage.getStore() || GLOBAL_CONTEXT;
}

export function newWebLinkContext() {
  return { webUrl: null, activeSession: null, pairing: null };
}

export function runWithWebLinkContext(context, fn) {
  return webLinkStorage.run(context, fn);
}

export function clearWebLinkSession() {
  const context = webLinkCtx();
  context.activeSession = null;
  context.pairing = null;
}

function webLinkBase() {
  return webLinkCtx().webUrl || webLinkConfig().url;
}

export function getWebLinkContextSnapshot() {
  const context = webLinkCtx();
  return {
    webUrl: webLinkBase(),
    activeSession: context.activeSession ? { ...context.activeSession } : null,
  };
}

export function webLinkEnabled() {
  return Boolean(webLinkBase());
}

/** 本机免配对模式：与前端 PAE_WEB_LINK_ALLOW_UNPAIRED=1 配套，未配对时自动接管在线浏览器会话。 */
export function webLinkAllowUnpaired() {
  return ["1", "true", "yes"].includes(
    String(process.env.PAE_WEB_LINK_ALLOW_UNPAIRED || "").trim().toLowerCase(),
  );
}

export function hasWebSession() {
  return Boolean(webLinkCtx().activeSession);
}

export function resetWebSession() {
  clearWebLinkSession();
}

async function send(method, pathname, { body, token } = {}) {
  const base = webLinkBase();
  if (!base) throw new ToolError("web_not_configured", "未配置网页联动服务地址 PAE_MCP_WEB_URL");
  const headers = { accept: "application/json" };
  if (body !== undefined) headers["content-type"] = "application/json";
  if (token) headers["x-pae-link-token"] = token;
  let response;
  try {
    response = await fetch(`${base}${PREFIX}${pathname}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
  } catch {
    throw new ToolError("web_unreachable", "无法连接网页联动服务，请确认 PAE_MCP_WEB_URL 指向已运行的 PAE 网页服务");
  }
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok || !payload || payload.ok === false) {
    const failure = payload && payload.error ? payload.error : {};
    const code = typeof failure.code === "string" && failure.code ? failure.code : `web_http_${response.status}`;
    const message = typeof failure.message === "string" && failure.message
      ? failure.message
      : "网页联动服务返回了错误";
    throw new ToolError(code, message, failure.details);
  }
  return payload;
}

async function claimWithCode(code, agentName) {
  const root = dataRoot();
  const resolvedRoot = root && await realpath(root).catch((error) => {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw new ToolError("missing_data_root", "无法读取 MCP 配置的本地数据根");
  });
  const marker = await readRootMarker(resolvedRoot);
  const payload = await send("POST", "/claim", {
    body: { code, agent_name: agentName || "pae-mcp", ...(marker?.root_id ? { root_id: marker.root_id } : {}) },
  });
  if (!payload.session_id || !payload.agent_token) {
    throw new ToolError("web_invalid_response", "网页联动服务的配对响应缺少会话信息");
  }
  webLinkCtx().activeSession = {
    sessionId: String(payload.session_id),
    agentToken: String(payload.agent_token),
    agentName: String(payload.agent_name || agentName || "pae-mcp"),
  };
  return webLinkCtx().activeSession;
}

export async function pairWebSession({ code, agentName } = {}) {
  const config = webLinkConfig();
  if (!config.url) {
    throw new ToolError("web_not_configured", "未配置 PAE_MCP_WEB_URL，无法配对网页会话");
  }
  const pairCode = String(code || "").trim();
  if (!pairCode) {
    throw new ToolError("web_pair_code_missing", "缺少网页配对码：请从网页联动面板复制配对码后传给 pair_web_session");
  }
  return claimWithCode(pairCode, agentName);
}

async function ensureSession() {
  const context = webLinkCtx();
  if (context.activeSession) return context.activeSession;
  const config = webLinkConfig();
  if (!config.url) throw new ToolError("web_not_configured", "未配置 PAE_MCP_WEB_URL，无法连接网页会话");
  if (webLinkAllowUnpaired()) return adoptLocalSession();
  throw new ToolError("web_not_paired", "网页会话尚未配对：请先调用 pair_web_session 并提供网页联动面板中的配对码（或开启本机免配对模式 PAE_WEB_LINK_ALLOW_UNPAIRED=1）");
}

/** 免配对模式：列出在线会话并接管最近活跃的一个。 */
async function adoptLocalSession() {
  const listed = await send("GET", "/sessions");
  const sessions = Array.isArray(listed.sessions) ? listed.sessions : [];
  const target = sessions[0];
  if (!target || typeof target.session_id !== "string") {
    throw new ToolError(
      "web_not_paired",
      "没有在线的网页会话可免配对接管；请打开 PAE 网页（http://127.0.0.1:3000）后重试",
    );
  }
  const adopted = await send("POST", `/sessions/${encodeURIComponent(target.session_id)}/adopt`);
  if (!adopted.session_id || !adopted.agent_token) {
    throw new ToolError("web_invalid_response", "网页联动服务的免配对接管响应缺少会话信息");
  }
  webLinkCtx().activeSession = {
    sessionId: String(adopted.session_id),
    agentToken: String(adopted.agent_token),
    agentName: String(adopted.agent_name || "pae-mcp-local"),
  };
  return webLinkCtx().activeSession;
}

async function withSession(operation) {
  const session = await ensureSession();
  return operation(session);
}

export async function getWebState() {
  return withSession((session) => send(
    "GET",
    `/sessions/${encodeURIComponent(session.sessionId)}/state`,
    { token: session.agentToken },
  ));
}

export async function bindWebGroup({ localGroup, webGroupId }) {
  const body = { local_group: localGroup };
  if (webGroupId) body.web_group_id = webGroupId;
  return withSession((session) => send(
    "POST",
    `/sessions/${encodeURIComponent(session.sessionId)}/bind`,
    { token: session.agentToken, body },
  ));
}

export async function postLocate({ expectedVersion, target }) {
  return withSession((session) => send(
    "POST",
    `/sessions/${encodeURIComponent(session.sessionId)}/locate`,
    { token: session.agentToken, body: { expected_version: expectedVersion, target } },
  ));
}

export async function postApplyCommand({ kind, params, expectedVersion, expectedGroupId }) {
  const body = { kind, params, expected_version: expectedVersion };
  if (expectedGroupId) body.expected_group_id = expectedGroupId;
  return withSession((session) => send(
    "POST",
    `/sessions/${encodeURIComponent(session.sessionId)}/apply`,
    { token: session.agentToken, body },
  ));
}

export async function getCommand(requestId) {
  return withSession((session) => send(
    "GET",
    `/sessions/${encodeURIComponent(session.sessionId)}/commands/${encodeURIComponent(requestId)}`,
    { token: session.agentToken },
  ));
}

export function webSessionInfo() {
  const session = webLinkCtx().activeSession;
  return session
    ? { sessionId: session.sessionId, agentName: session.agentName }
    : null;
}

export async function loadWebStateForInjection() {
  if (!webLinkEnabled()) return null;
  try {
    if (!webLinkCtx().activeSession) {
      if (!webLinkAllowUnpaired()) return null;
      await ensureSession();
    }
    return await getWebState();
  } catch (error) {
    const code = error instanceof ToolError ? error.code : "internal_error";
    process.stderr.write(`pae-mcp web-link 上下文不可用，回退本地数据 code=${code}\n`);
    return null;
  }
}

/** 供注入逻辑区分配对状态：not_configured / not_paired / ok(state) / error(ToolError)。 */
export async function loadWebStateOutcome() {
  if (!webLinkEnabled()) return { kind: "not_configured" };
  try {
    await ensureSession();
    const state = await getWebState();
    return { kind: "ok", state };
  } catch (error) {
    if (error instanceof ToolError && error.code === "web_not_paired") {
      return { kind: "not_paired" };
    }
    return { kind: "error", error: error instanceof ToolError ? error : new ToolError("web_unreachable", "无法连接网页联动服务，请确认 PAE_MCP_WEB_URL 指向已运行的 PAE 网页服务") };
  }
}
