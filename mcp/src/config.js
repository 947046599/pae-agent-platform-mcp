function pendingFlagValue(argv, flag) {
  const index = argv.indexOf(flag);
  if (index >= 0 && argv[index + 1] && !argv[index + 1].startsWith("--")) return argv[index + 1];
  const joined = argv.find((item) => item.startsWith(`${flag}=`));
  return joined ? joined.slice(flag.length + 1) : "";
}

function argValue(name) {
  const argv = process.argv.slice(2);
  return String(pendingFlagValue(argv, `--${name}`) || "").trim();
}

export function communityConfig() {
  const stateUrl = String(process.env.PAE_MCP_COMMUNITY_STATE_URL || "").trim()
    || argValue("community-state-url");
  return { stateUrl };
}

function validateHttpUrl(value, envName) {
  let parsed;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error(`${envName} 不是合法的 URL`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`${envName} 只支持 http/https`);
  }
  return parsed.toString().replace(/\/+$/, "");
}

export function webLinkConfig() {
  const url = String(process.env.PAE_MCP_WEB_URL || "").trim() || argValue("web-url");
  return { url };
}

function positiveInt(raw, fallback, { name, min, max }) {
  if (raw === undefined || raw === null || raw === "") return fallback;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`${name} 必须是 ${min}-${max} 的整数`);
  }
  return value;
}

/** Streamable HTTP /mcp 配置；示例默认只绑定 localhost，容器内显式 0.0.0.0 由宿主机 loopback 映射。 */
export function httpConfig(overrides = {}) {
  const env = process.env;
  const envOrigins = String(env.PAE_MCP_HTTP_ALLOWED_ORIGINS || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  const base = {
    host: String(env.PAE_MCP_HTTP_HOST || "").trim() || "127.0.0.1",
    port: positiveInt(env.PAE_MCP_HTTP_PORT, 8787, { name: "PAE_MCP_HTTP_PORT", min: 0, max: 65535 }),
    token: String(env.PAE_MCP_HTTP_TOKEN || ""),
    // bearer（默认）| none：none 仅允许环回绑定，供本机开发免鉴权试用
    authMode: String(env.PAE_MCP_HTTP_AUTH || "").trim().toLowerCase() || "bearer",
    allowedOrigins: envOrigins,
    maxSessions: positiveInt(env.PAE_MCP_HTTP_MAX_SESSIONS, 32, { name: "PAE_MCP_HTTP_MAX_SESSIONS", min: 1, max: 1000 }),
    sessionIdleMs: positiveInt(
      env.PAE_MCP_HTTP_SESSION_IDLE_MS,
      30 * 60 * 1000,
      { name: "PAE_MCP_HTTP_SESSION_IDLE_MS", min: 30 * 1000, max: 24 * 60 * 60 * 1000 },
    ),
    bodyLimitBytes: positiveInt(
      env.PAE_MCP_HTTP_BODY_LIMIT_BYTES,
      2 * 1024 * 1024,
      { name: "PAE_MCP_HTTP_BODY_LIMIT_BYTES", min: 1024, max: 32 * 1024 * 1024 },
    ),
    primaryFrontendUrl: String(env.PAE_PRIMARY_FRONTEND_URL || "").trim(),
  };
  const merged = { ...base, ...overrides };
  if (Array.isArray(overrides.allowedOrigins)) merged.allowedOrigins = overrides.allowedOrigins.slice();
  return merged;
}

/** HTTP 模式启动校验：默认强制 Bearer；none 仅限环回；参数范围。 */
export function validateHttpConfig(config) {
  if (config.authMode !== "bearer" && config.authMode !== "none") {
    throw new Error("PAE_MCP_HTTP_AUTH 只能是 bearer 或 none");
  }
  if (config.authMode === "none") {
    const loopback = ["127.0.0.1", "localhost", "::1"].includes(String(config.host || "").trim().toLowerCase());
    if (!loopback) {
      throw new Error("PAE_MCP_HTTP_AUTH=none 仅允许绑定环回地址（127.0.0.1/localhost），禁止无鉴权对外暴露");
    }
  } else if (!config.token) {
    throw new Error("PAE_MCP_HTTP_TOKEN 未配置：远程 HTTP 模式强制 Bearer 鉴权，无令牌拒绝启动");
  }
  if (!config.host || /[\s/]/.test(config.host)) {
    throw new Error("PAE_MCP_HTTP_HOST 不合法");
  }
  if (config.primaryFrontendUrl) {
    const loopback = ["127.0.0.1", "localhost", "::1"].includes(String(config.host || "").trim().toLowerCase());
    if (!loopback) throw new Error("PAE_PRIMARY_FRONTEND_URL 只允许在环回绑定模式下使用");
    config.primaryFrontendUrl = validateHttpUrl(config.primaryFrontendUrl, "PAE_PRIMARY_FRONTEND_URL");
  }
  positiveInt(config.port, 0, { name: "PAE_MCP_HTTP_PORT", min: 0, max: 65535 });
  return config;
}

export function validateStartupConfig() {
  const { stateUrl } = communityConfig();
  if (stateUrl) validateHttpUrl(stateUrl, "PAE_MCP_COMMUNITY_STATE_URL");
  const web = webLinkConfig();
  if (web.url) validateHttpUrl(web.url, "PAE_MCP_WEB_URL");
}
