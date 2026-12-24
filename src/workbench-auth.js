import crypto from "node:crypto";

export const WORKBENCH_COOKIE = "pae_workbench_session";
const DEFAULT_TICKET_TTL_MS = 5 * 60 * 1000;
const DEFAULT_SESSION_TTL_MS = 30 * 24 * 60 * 60 * 1000;

function base64Url(buffer) {
  return Buffer.from(buffer).toString("base64url");
}

function digest(value) {
  return crypto.createHash("sha256").update(String(value || "")).digest("base64url");
}

function signature(key, payload) {
  return base64Url(crypto.createHmac("sha256", key).update(payload).digest());
}

function sameSignature(left, right) {
  const a = Buffer.from(String(left || ""));
  const b = Buffer.from(String(right || ""));
  return a.length > 0 && a.length === b.length && crypto.timingSafeEqual(a, b);
}

function cookieValue(req) {
  const header = String(req.headers.cookie || "");
  for (const item of header.split(";")) {
    const separator = item.indexOf("=");
    if (separator < 1) continue;
    if (item.slice(0, separator).trim() !== WORKBENCH_COOKIE) continue;
    return item.slice(separator + 1).trim();
  }
  return "";
}

export function createWorkbenchAuth(options = {}) {
  const key = crypto.createHash("sha256")
    .update(String(options.secret || crypto.randomBytes(32).toString("hex")))
    .digest();
  const now = options.now || Date.now;
  const ticketTtlMs = options.ticketTtlMs ?? DEFAULT_TICKET_TTL_MS;
  const sessionTtlMs = options.sessionTtlMs ?? DEFAULT_SESSION_TTL_MS;
  const tickets = new Map();

  function prune() {
    const current = now();
    for (const [id, item] of tickets) {
      if (item.expiresAt <= current) tickets.delete(id);
    }
  }

  function ticketUrl(workbenchUrl, scope) {
    prune();
    const ticket = crypto.randomBytes(32).toString("base64url");
    tickets.set(digest(ticket), { scope: String(scope), expiresAt: now() + ticketTtlMs });
    return `${workbenchUrl}#ticket=${encodeURIComponent(ticket)}`;
  }

  function issueSession(ticket, expectedScope) {
    const id = digest(ticket);
    const item = tickets.get(id);
    if (!item || item.expiresAt <= now()) {
      tickets.delete(id);
      return null;
    }
    tickets.delete(id);
    if (expectedScope !== undefined && item.scope !== String(expectedScope)) return null;
    const payload = base64Url(JSON.stringify({
      scope: item.scope,
      expiresAt: now() + sessionTtlMs,
      nonce: crypto.randomBytes(16).toString("base64url"),
    }));
    return `${payload}.${signature(key, payload)}`;
  }

  function verifySession(value, expectedScope) {
    const [payload, supplied] = String(value || "").split(".");
    if (!payload || !supplied || !sameSignature(signature(key, payload), supplied)) return false;
    let data;
    try {
      data = JSON.parse(Buffer.from(payload, "base64url").toString("utf8"));
    } catch {
      return false;
    }
    return data
      && typeof data === "object"
      && typeof data.scope === "string"
      && data.scope === String(expectedScope)
      && Number.isFinite(data.expiresAt)
      && data.expiresAt > now();
  }

  function sessionCookie(value, { secure = false } = {}) {
    return [
      `${WORKBENCH_COOKIE}=${value}`,
      "Path=/workbench",
      `Max-Age=${Math.floor(sessionTtlMs / 1000)}`,
      "HttpOnly",
      "SameSite=Strict",
      ...(secure ? ["Secure"] : []),
    ].join("; ");
  }

  function sessionFromRequest(req, expectedScope) {
    return verifySession(cookieValue(req), expectedScope);
  }

  return { ticketUrl, issueSession, verifySession, sessionCookie, sessionFromRequest };
}

export function workbenchScope(token) {
  return token ? digest(token) : "local";
}
