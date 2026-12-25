import crypto from "node:crypto";
import { ToolError } from "../errors.js";
import { dataRoot, defaultGroupName, loadGroup, sanitizeDisplayName } from "../groups.js";
import { listSkills } from "../lib/skills.js";
import { getWorkbenchContext } from "../lib/workbench-context.js";

const SERVICE_SLOTS = ["log", "logP", "logD", "plot", "stats"];
const MOUNT_SLOTS = ["profiling", "host", ...SERVICE_SLOTS];
const PAGE_SKILLS = {
  "kv-calculator": "kv-calculator",
  "vllm-scheduler": "vllm-scheduler",
  "host-analysis": "host-analysis",
  "workload-analysis": "profiling-query",
  "usage-guide": "usage-guide",
};

function mountSummary(manifest) {
  const mounts = {};
  for (const slot of MOUNT_SLOTS) {
    const entry = SERVICE_SLOTS.includes(slot) ? manifest.serviceLog?.[slot] : manifest[slot];
    if (entry) mounts[slot] = sanitizeDisplayName(entry.name || entry.path || slot);
  }
  return mounts;
}

function missingDomains(mounts) {
  const missing = [];
  if (!mounts.profiling) missing.push("profiling");
  if (!mounts.log && !mounts.logP && !mounts.logD) missing.push("serviceLog");
  if (!mounts.host) missing.push("host");
  return missing;
}

async function groupContext(group) {
  if (!group) return { group: null, warnings: [] };
  if (!dataRoot()) {
    return {
      group: { id: group, name: null, ready: false, mounts: {}, missing: [] },
      warnings: ["未配置本地数据根，数据组挂载信息不可用"],
    };
  }
  try {
    const loaded = await loadGroup(group);
    const mounts = mountSummary(loaded.manifest);
    return {
      group: {
        id: loaded.group,
        name: loaded.manifest.name || loaded.group,
        ready: true,
        mounts,
        missing: missingDomains(mounts),
      },
      warnings: [],
    };
  } catch (error) {
    if (!(error instanceof ToolError)) throw error;
    return {
      group: { id: group, name: null, ready: false, mounts: {}, missing: [] },
      warnings: [`数据组上下文不可用：${error.message}`],
    };
  }
}

async function skillCatalog(warnings) {
  try {
    return (await listSkills()).map((item) => ({
      id: item.id,
      name: item.name,
      description: item.description,
      status: item.status,
    }));
  } catch {
    warnings.push("Skill 目录当前不可用");
    return [];
  }
}

function contextVersion(value) {
  return crypto.createHash("sha256").update(JSON.stringify(value)).digest("hex").slice(0, 16);
}

export async function handleGetAnalysisContext() {
  const current = getWorkbenchContext();
  const fallbackGroup = dataRoot() ? defaultGroupName() : null;
  const selectedGroup = current.group || fallbackGroup;
  const loadedGroup = await groupContext(selectedGroup);
  const page = current.page ? { id: current.page.id, title: current.page.title } : null;
  const pageContext = current.page_state || null;
  const warnings = [...loadedGroup.warnings];
  if (current.status === "background") warnings.push("工作台页面在后台，使用最近一次快照");
  if (current.status === "unavailable") warnings.push("没有可用的工作台页面状态");
  const available = await skillCatalog(warnings);
  const recommended = page && PAGE_SKILLS[page.id] ? [PAGE_SKILLS[page.id]] : [];
  const versionInput = {
    status: current.status,
    page,
    page_context: pageContext,
    group: loadedGroup.group,
  };
  return {
    ok: true,
    context_version: contextVersion(versionInput),
    captured_at: new Date().toISOString(),
    status: current.status,
    age_ms: current.age_ms ?? null,
    page,
    page_context: pageContext,
    group: loadedGroup.group,
    skills: { active: [], available, recommended },
    warnings,
  };
}
