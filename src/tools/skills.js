import { ToolError } from "../errors.js";
import { dataRoot, defaultGroupName, loadGroup } from "../groups.js";
import {
  activateSkill,
  listSkills,
  readSkillFile,
  skillDomainInfo,
  HOST_PROVIDED_TOOLS,
} from "../lib/skills.js";
import { TOOLS } from "./definitions.js";

const SERVER_TOOL_NAMES = new Set(TOOLS.map((tool) => tool.name));
const DOMAIN_MOUNT_KEY = {
  profiling: "profiling",
  serviceLog: "serviceLog",
  host: "host",
};
const OFFLINE_CAPABLE = new Set(["kv-calculator", "usage-guide", "web-fetch"]);

function publicSkill(item) {
  return {
    id: item.id,
    name: item.name,
    description: item.description,
    status: item.status,
    tools: item.tools.filter((name) => SERVER_TOOL_NAMES.has(name)),
    hostProvidedTools: item.tools.filter((name) => HOST_PROVIDED_TOOLS.includes(name)),
  };
}

export async function handleListSkills() {
  const items = await listSkills();
  return {
    ok: true,
    items: items.map(publicSkill),
    note: "本服务器按 MCP 会话保留 Skill 激活状态：领域工具调用前需先 activate_skill(id)，新会话需要重新激活；fetch_url / read_fetch 为宿主联网工具，本服务器不提供抓取。",
  };
}

export async function handleActivateSkill(args) {
  const result = await activateSkill(args.id);
  return {
    ...result,
    tools: result.tools.filter((name) => SERVER_TOOL_NAMES.has(name)),
    mappingNote: result.hostProvidedTools.length
      ? "工具声明中的 fetch_url / read_fetch 由宿主的联网/分页能力提供，本服务器不暴露抓取或任意地址访问工具。"
      : undefined,
  };
}

export async function handleReadSkillFile(args) {
  return readSkillFile(args.id, args.path);
}

async function tryLoadGroup(args) {
  if (args.group) return loadGroup(args.group);
  if (!dataRoot()) return null;
  try {
    return await loadGroup(defaultGroupName());
  } catch (error) {
    if (error instanceof ToolError && (error.code === "missing_group" || error.code === "missing_manifest")) return null;
    throw error;
  }
}

function mountedDomains(loaded) {
  if (!loaded) return null;
  const manifest = loaded.manifest;
  const out = {
    profiling: Boolean(manifest.profiling),
    serviceLog: Boolean(manifest.serviceLog),
    host: Boolean(manifest.host),
    memory: Boolean(manifest.memory),
  };
  return out;
}

function missingDomains(domains, mounted) {
  if (!mounted) return domains.slice();
  return domains.filter((domain) => !mounted[DOMAIN_MOUNT_KEY[domain]]);
}

function skillReady(id, domains, mounted) {
  if (OFFLINE_CAPABLE.has(id)) return true;
  if (!domains.length) return true;
  if (!mounted) return false;
  return domains.some((domain) => Boolean(mounted[DOMAIN_MOUNT_KEY[domain]]));
}

export async function handleSkillDetect(args) {
  const listed = await listSkills();
  const item = listed.find((entry) => entry.id === args.skill_id);
  if (!item) throw new ToolError("missing_skill", `未找到 Skill：${args.skill_id}`);
  const loaded = await tryLoadGroup(args);
  const mounted = mountedDomains(loaded);
  const domains = skillDomainInfo(item.id);
  const missing = missingDomains(domains, mounted);
  const ready = skillReady(item.id, domains, mounted);
  const result = {
    ok: true,
    skill_id: item.id,
    name: item.name,
    description: item.description,
    domains,
    mounted,
    matchedDomains: mounted ? domains.filter((domain) => mounted[DOMAIN_MOUNT_KEY[domain]]) : [],
    missingDomains: missing,
    ready,
    tools: item.tools.filter((name) => SERVER_TOOL_NAMES.has(name)),
    hostProvidedTools: item.tools.filter((name) => HOST_PROVIDED_TOOLS.includes(name)),
    availableTools: Array.from(SERVER_TOOL_NAMES).sort(),
    message: item.description,
  };
  if (loaded) {
    result.group = loaded.group;
    result.groupName = loaded.manifest.name || loaded.group;
  } else {
    result.group = args.group || null;
    result.groupName = null;
    result.note = "未找到可用的数据组；仍可读取技能说明或显式传参计算显存。";
  }
  return result;
}
