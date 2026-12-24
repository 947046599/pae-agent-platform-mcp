import fsp from "node:fs/promises";
import { lstatSync, readFileSync } from "node:fs";
import path from "node:path";
import { ToolError } from "./errors.js";
import { findReferenceRoot, isReferenceSection, resolveReferenceTarget } from "./reference-roots.js";

const MANIFEST_NAME = "pae-group.json";
const ROOT_MARKER_NAME = ".pae-mcp-root.json";
const GROUP_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export async function readRootMarker(rootReal) {
  if (!rootReal) return null;
  const markerPath = path.join(rootReal, ROOT_MARKER_NAME);
  let real;
  try {
    real = await fsp.realpath(markerPath);
  } catch {
    return null;
  }
  if (!isInside(rootReal, real)) throw new ToolError("path_outside_root", "数据根标记指向授权范围之外");
  const handle = await fsp.open(real, "r");
  try {
    const stat = await handle.stat();
    if (!stat.isFile() || stat.size > 4096) throw new ToolError("invalid_root_marker", "数据根标记不是有效的小文件");
    const data = JSON.parse(await handle.readFile("utf8"));
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new ToolError("invalid_root_marker", "数据根标记必须是 JSON 对象");
    }
    return {
      version: Number(data.version) || 1,
      root_id: typeof data.root_id === "string" && data.root_id ? data.root_id : null,
      name: typeof data.name === "string" ? data.name : "",
    };
  } catch (error) {
    if (error instanceof ToolError) throw error;
    throw new ToolError("invalid_root_marker", "数据根标记无法解析");
  } finally {
    await handle.close();
  }
}

export function dataRoot() {
  const raw = String(process.env.PAE_MCP_DATA_ROOT || "").trim();
  return raw ? path.resolve(raw) : null;
}

export function defaultGroupName() {
  if (dataRoot()) {
    const file = path.join(dataRoot(), ".pae-active-group");
    try {
      const stat = lstatSync(file);
      if (stat.isFile() && stat.size <= 64) {
        const active = readFileSync(file, "utf8").trim();
        if (GROUP_NAME_RE.test(active)) return active;
      }
    } catch (error) {
      if (error.code !== "ENOENT") throw new ToolError("invalid_group", "无法读取工作台选中组");
    }
  }
  return String(process.env.PAE_MCP_GROUP || "default").trim() || "default";
}

function isInside(base, target) {
  const rel = path.relative(base, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

export async function resolveInside(baseReal, relativePath) {
  const rel = String(relativePath || "").trim();
  if (!rel) throw new ToolError("invalid_manifest", "数据组清单中的路径为空");
  if (path.isAbsolute(rel) || rel.includes("\0")) {
    throw new ToolError("invalid_manifest", "数据组清单只能使用数据根内的相对路径");
  }
  const joined = path.resolve(baseReal, rel);
  if (!isInside(baseReal, joined)) throw new ToolError("path_outside_root", "路径超出数据组授权范围");
  let real;
  try {
    real = await fsp.realpath(joined);
  } catch {
    throw new ToolError("missing_data", "数据组清单指向的文件或目录不存在");
  }
  if (!isInside(baseReal, real)) throw new ToolError("path_outside_root", "符号链接指向数据组授权范围之外");
  return real;
}

export function sanitizeDisplayName(name) {
  const text = String(name || "").replace(/[\\/]+/g, "/");
  return text.split("/").filter(Boolean).pop() || "未命名数据";
}

export async function listGroups(includeArchived = false) {
  const root = dataRoot();
  if (!root) return { configured: false, root: null, groups: [] };
  let names;
  try {
    names = await fsp.readdir(root, { withFileTypes: true });
  } catch {
    throw new ToolError("missing_data_root", "配置的本地数据根不存在或不可读取");
  }
  let rootReal = root;
  try {
    rootReal = await fsp.realpath(root);
  } catch {
    throw new ToolError("missing_data_root", "配置的本地数据根不存在或不可读取");
  }
  const marker = await readRootMarker(rootReal);
  const groups = [];
  for (const entry of names) {
    if (!entry.isDirectory()) continue;
    if (!GROUP_NAME_RE.test(entry.name)) continue;
    try {
      const loaded = await loadGroup(entry.name, includeArchived);
      groups.push({
        group: loaded.group,
        name: loaded.manifest.name || loaded.group,
        description: loaded.manifest.description || "",
        web_group_id: typeof loaded.manifest.web_group_id === "string" ? loaded.manifest.web_group_id : null,
        hasProfiling: Boolean(loaded.manifest.profiling),
        hasServiceLog: Boolean(loaded.manifest.serviceLog),
        hasHost: Boolean(loaded.manifest.host),
      });
    } catch {
      // 清单损坏的组不列出，具体错误在按名访问时返回
    }
  }
  return {
    configured: true,
    root: rootReal,
    root_id: marker ? marker.root_id : null,
    root_name: marker ? marker.name : "",
    groups,
  };
}

export async function loadGroup(requestedName, includeArchived = false) {
  const root = dataRoot();
  if (!root) {
    throw new ToolError("missing_data_root", "未配置本地数据根（PAE_MCP_DATA_ROOT），无法读取数据组");
  }
  const group = String(requestedName || defaultGroupName()).trim();
  if (!GROUP_NAME_RE.test(group)) throw new ToolError("invalid_argument", "数据组名称不合法");
  let rootReal;
  try {
    rootReal = await fsp.realpath(root);
  } catch {
    throw new ToolError("missing_data_root", "配置的本地数据根不存在");
  }
  let groupReal;
  try {
    groupReal = await fsp.realpath(path.join(rootReal, group));
  } catch {
    throw new ToolError("missing_group", `数据组不存在：${group}`);
  }
  if (!isInside(rootReal, groupReal)) throw new ToolError("path_outside_root", "数据组目录超出授权数据根");
  const manifestPath = path.join(groupReal, MANIFEST_NAME);
  let manifestReal;
  try {
    manifestReal = await fsp.realpath(manifestPath);
  } catch {
    throw new ToolError("missing_manifest", `数据组 ${group} 缺少 ${MANIFEST_NAME} 清单`);
  }
  if (!isInside(groupReal, manifestReal)) {
    throw new ToolError("path_outside_root", "数据组清单指向授权数据组范围之外");
  }
  let raw;
  let manifestStamp;
  let handle;
  try {
    handle = await fsp.open(manifestReal, "r");
  } catch {
    throw new ToolError("missing_manifest", `数据组 ${group} 缺少 ${MANIFEST_NAME} 清单`);
  }
  try {
    const stat = await handle.stat();
    if (!stat.isFile()) throw new ToolError("invalid_manifest", "数据组清单不是普通文件");
    if (stat.size > 256 * 1024) throw new ToolError("invalid_manifest", "数据组清单过大");
    raw = await handle.readFile("utf8");
    manifestStamp = stat.mtimeMs;
  } finally {
    await handle.close();
  }
  let manifest;
  try {
    manifest = JSON.parse(raw);
  } catch {
    throw new ToolError("invalid_manifest", `数据组 ${group} 的清单不是合法 JSON`);
  }
  if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
    throw new ToolError("invalid_manifest", "数据组清单必须是 JSON 对象");
  }
  if (manifest.workbenchArchived && !includeArchived) throw new ToolError("missing_group", "数据组已归档，请先恢复");
  return {
    root: rootReal,
    group,
    dir: groupReal,
    manifest,
    manifestStamp,
  };
}

export async function resolveGroupPath(loaded, rel) {
  return resolveInside(loaded.dir, rel);
}

export async function resolveManifestPath(loaded, section) {
  if (isReferenceSection(section)) return (await resolveReferenceTarget(section)).real;
  const relative = typeof section === "string" ? section : section?.path;
  return resolveGroupPath(loaded, relative);
}

async function referenceRootFor(loaded) {
  const section = loaded.manifest?.profiling;
  if (!isReferenceSection(section)) return null;
  loaded.referenceRootPromise ??= findReferenceRoot(section.root_id);
  return loaded.referenceRootPromise;
}

export async function resolveInsideAuthorized(loaded, absolutePath) {
  let real;
  try {
    real = await fsp.realpath(absolutePath);
  } catch {
    throw new ToolError("missing_data", "数据文件不存在");
  }
  const referenceRoot = await referenceRootFor(loaded);
  if (!isInside(loaded.dir, real) && !(referenceRoot && isInside(referenceRoot.path, real))) {
    throw new ToolError("path_outside_root", "数据文件超出数据组授权范围");
  }
  return real;
}

export async function safeReadGroupFile(loaded, absolutePath, maxBytes, label) {
  const real = await resolveInsideAuthorized(loaded, absolutePath);
  const stat = await fsp.stat(real);
  if (!stat.isFile()) throw new ToolError("missing_data", `${label} 不是文件`);
  if (stat.size > maxBytes) throw new ToolError("input_too_large", `${label} 超过允许的大小上限`);
  return { path: real, buffer: await fsp.readFile(real), stamp: `${stat.size}:${stat.mtimeMs}` };
}
