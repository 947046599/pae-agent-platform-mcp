import fsp from "node:fs/promises";
import path from "node:path";
import { ToolError } from "../errors.js";
import { RUNTIME_ROOT } from "./runtime.js";

const SKILLS_ROOT = path.join(RUNTIME_ROOT, "skills");
const CATALOG_PATH = path.join(SKILLS_ROOT, "catalog.json");
const SKILL_ID_RE = /^[a-z0-9][a-z0-9-]*$/;
const REFERENCE_RE = /^references\/[A-Za-z0-9._/-]+$/;
const MAX_SKILL_BYTES = 1024 * 1024;
const MAX_BODY_CHARS = 32000;
const HOST_PROVIDED_TOOLS = ["fetch_url", "read_fetch"];

const SKILL_DOMAINS = {
  "profiling-query": ["profiling"],
  "kv-calculator": ["serviceLog", "profiling"],
  "vllm-scheduler": ["serviceLog"],
  "host-analysis": ["host"],
  "usage-guide": [],
  "community-daily": [],
  "web-fetch": [],
};

let catalogCache = null;

async function readCatalog() {
  if (catalogCache) return catalogCache;
  let raw;
  try {
    raw = await fsp.readFile(CATALOG_PATH, "utf8");
  } catch {
    throw new ToolError("missing_skill_catalog", "仓库缺少 skills/catalog.json 技能目录");
  }
  let data;
  try {
    data = JSON.parse(raw);
  } catch {
    throw new ToolError("invalid_skill_catalog", "skills/catalog.json 不是合法 JSON");
  }
  if (!data || !Array.isArray(data.items)) {
    throw new ToolError("invalid_skill_catalog", "skills/catalog.json 缺少 items 数组");
  }
  const items = data.items.filter((item) => item && typeof item === "object"
    && typeof item.id === "string" && SKILL_ID_RE.test(item.id));
  catalogCache = items;
  return items;
}

function inside(base, target) {
  const rel = path.relative(base, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

async function skillRootReal() {
  try {
    return await fsp.realpath(SKILLS_ROOT);
  } catch {
    throw new ToolError("missing_skill_catalog", "仓库缺少 skills 目录");
  }
}

function normalizeItem(item) {
  return {
    id: item.id,
    name: String(item.name || item.id),
    description: String(item.description || ""),
    status: String(item.status || "ready"),
    tools: Array.isArray(item.tools) ? item.tools.filter((name) => typeof name === "string") : [],
  };
}

async function findSkill(id) {
  const key = String(id || "").trim();
  if (!SKILL_ID_RE.test(key)) throw new ToolError("invalid_argument", "Skill id 格式不合法");
  const items = await readCatalog();
  const item = items.find((entry) => entry.id === key);
  if (!item) throw new ToolError("missing_skill", `未找到 Skill：${key}`);
  return normalizeItem(item);
}

async function readSkillText(id, relativePath, label) {
  const root = await skillRootReal();
  const joined = path.resolve(root, id, relativePath);
  if (!inside(path.join(root, id), joined)) {
    throw new ToolError("path_outside_root", `${label} 超出 Skill 目录授权范围`);
  }
  let real;
  try {
    real = await fsp.realpath(joined);
  } catch {
    throw new ToolError("missing_skill_file", `未找到 ${label}`);
  }
  if (!inside(root, real)) throw new ToolError("path_outside_root", `${label} 通过符号链接超出 Skill 目录`);
  let stat;
  try {
    stat = await fsp.stat(real);
  } catch {
    throw new ToolError("missing_skill_file", `未找到 ${label}`);
  }
  if (!stat.isFile()) throw new ToolError("missing_skill_file", `${label} 不是文件`);
  if (stat.size > MAX_SKILL_BYTES) throw new ToolError("input_too_large", `${label} 超过大小上限`);
  return fsp.readFile(real, "utf8");
}

async function listReferences(id) {
  const root = await skillRootReal();
  const dir = path.join(root, id, "references");
  let names;
  try {
    names = await fsp.readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const out = [];
  for (const entry of names.sort((a, b) => a.name.localeCompare(b.name))) {
    if (!entry.isFile()) continue;
    const rel = `references/${entry.name}`;
    if (!REFERENCE_RE.test(rel)) continue;
    try {
      const info = await fsp.stat(path.join(dir, entry.name));
      out.push({ path: rel, bytes: info.size });
    } catch {
      // 无法读取的文件不列入参考清单
    }
  }
  return out;
}

function clampBody(text) {
  const body = String(text || "");
  return {
    body: body.slice(0, MAX_BODY_CHARS),
    truncated: body.length > MAX_BODY_CHARS,
    totalChars: body.length,
  };
}

export async function listSkills() {
  const items = await readCatalog();
  return items.map((entry) => {
    const item = normalizeItem(entry);
    const hostTools = item.tools.filter((name) => HOST_PROVIDED_TOOLS.includes(name));
    return {
      id: item.id,
      name: item.name,
      description: item.description,
      status: item.status,
      tools: item.tools,
      hostProvidedTools: hostTools,
    };
  });
}

export async function activateSkill(id) {
  const item = await findSkill(id);
  const text = await readSkillText(item.id, "SKILL.md", `Skill ${item.id} 的 SKILL.md`);
  const capped = clampBody(text);
  const declaredOnServer = item.tools.filter((name) => !HOST_PROVIDED_TOOLS.includes(name));
  return {
    ok: true,
    id: item.id,
    name: item.name,
    description: item.description,
    status: item.status,
    tools: item.tools,
    serverTools: declaredOnServer,
    hostProvidedTools: item.tools.filter((name) => HOST_PROVIDED_TOOLS.includes(name)),
    references: await listReferences(item.id),
    ...capped,
    requiresActivation: declaredOnServer.length > 0,
  };
}

export async function readSkillFile(id, relativePath) {
  const item = await findSkill(id);
  const rel = String(relativePath || "").trim();
  if (!REFERENCE_RE.test(rel) || rel.includes("..") || rel.includes("\\")) {
    throw new ToolError("invalid_argument", "只能读取 Skill 目录下 references/ 中的文件（路径不得包含 ..）");
  }
  const text = await readSkillText(item.id, rel, rel);
  const capped = clampBody(text);
  return { ok: true, id: item.id, path: rel, ...capped };
}

export function skillDomainInfo(id) {
  const domains = SKILL_DOMAINS[id];
  return Array.isArray(domains) ? domains.slice() : [];
}

export function hostProvidedToolNames() {
  return HOST_PROVIDED_TOOLS.slice();
}

export { HOST_PROVIDED_TOOLS };
