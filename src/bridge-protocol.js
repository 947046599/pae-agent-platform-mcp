import crypto from "node:crypto";

export const PUBLIC_TOOLS = new Set([
  "search_community_prs",
  "refresh_community_daily",
  "get_model_structure",
  "get_usage_guide",
  "list_skills",
  "activate_skill",
  "read_skill_file",
  "pair_web_session",
  "get_web_context",
  "get_workbench_mounts",
  "locate_web",
]);

export const RESOURCE_PREFIXES = [
  "pae://host/",
  "pae://workload/",
  "pae://scheduler/",
  "pae://memory/",
];

export function newChannelCredential() {
  return {
    channelId: crypto.randomBytes(32).toString("base64url"),
    secret: crypto.randomBytes(32).toString("base64url"),
  };
}

export function hashChannelSecret(secret) {
  return crypto.createHash("sha256").update(String(secret || "")).digest("base64url");
}

export function channelSecretMatches(expectedHash, suppliedSecret) {
  const left = Buffer.from(String(expectedHash || ""));
  const right = Buffer.from(hashChannelSecret(suppliedSecret));
  return left.length > 0 && left.length === right.length && crypto.timingSafeEqual(left, right);
}

export function channelIdValid(channelId) {
  return /^[A-Za-z0-9_-]{40,64}$/.test(String(channelId || ""));
}

export function isPublicTool(name) {
  return PUBLIC_TOOLS.has(name);
}

export function isRelayedResource(uri) {
  return RESOURCE_PREFIXES.some((prefix) => String(uri || "").startsWith(prefix));
}
