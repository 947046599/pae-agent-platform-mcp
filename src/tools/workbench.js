import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { dataRoot, defaultGroupName, listGroups, loadGroup, resolveGroupPath, sanitizeDisplayName } from "../groups.js";
import { ToolError } from "../errors.js";
import { listReferenceRoots, resolveReferenceTarget } from "../reference-roots.js";

const serviceSlots = ["log", "logP", "logD", "plot", "stats"];
export const slots = ["profiling", "host", ...serviceSlots];
const invalid = message => new ToolError("invalid_argument", message);

function mountNames(manifest) {
  const mounts = {};
  for (const slot of slots) {
    const section = serviceSlots.includes(slot) ? manifest.serviceLog?.[slot] : manifest[slot];
    if (section) mounts[slot] = sanitizeDisplayName(section.name || section.path || slot);
  }
  return mounts;
}

export function assertSourceAvailable(loaded, slot) {
  const mounts = mountNames(loaded.manifest);
  if (mounts[slot]) throw invalid("此数据源已添加，请刷新数据组查看挂载状态");
  const mixed = slot === "log" && (mounts.logP || mounts.logD);
  const separated = (slot === "logP" || slot === "logD") && mounts.log;
  if (mixed || separated) throw invalid("混部日志与 P/D 分离日志互斥，请刷新数据组查看挂载状态");
}

export async function getWorkbench() {
  const listed = await listGroups(true);
  const groups = [];
  for (const { group, name } of listed.groups) {
    const { manifest } = await loadGroup(group, true);
    groups.push({ group, name, archived: Boolean(manifest.workbenchArchived), mounts: mountNames(manifest) });
  }
  const active = groups.find(item => !item.archived && item.group === defaultGroupName())?.group || null;
  return {
    ok: true,
    configured: listed.configured,
    active,
    groups,
    reference_roots: await listReferenceRoots(),
    url: "/workbench",
  };
}

async function atomicWrite(directory, filename, content) {
  const temporary = path.join(directory, ".pending-" + randomUUID());
  await fs.writeFile(temporary, content, { flag: "wx", mode: 0o600 });
  await fs.rename(temporary, path.join(directory, filename));
}

async function updateMount(loaded, { action, slot, path: relative, root_id: rootId }) {
  if (!slots.includes(slot)) throw invalid("请选择数据源类型");
  const manifest = loaded.manifest;
  const target = serviceSlots.includes(slot) ? (manifest.serviceLog ??= {}) : manifest;
  if (action === "unmount") {
    delete target[slot];
    if (target !== manifest && !Object.keys(target).length) delete manifest.serviceLog;
    return;
  }
  if (action === "reference") {
    if (slot !== "profiling") throw invalid("目前只有 Profiling 支持引用已有目录");
    const resolved = await resolveReferenceTarget({ mode: "reference", root_id: rootId, path: relative });
    const stat = await fs.stat(resolved.real);
    if (!stat.isDirectory() && !stat.isFile()) throw invalid("引用的 Profiling 路径必须是目录或文件");
    manifest.profiling = {
      mode: "reference",
      root_id: resolved.root.id,
      path: resolved.relative,
      name: sanitizeDisplayName(resolved.relative === "." ? resolved.root.name : resolved.relative),
    };
    return;
  }
  if (!relative || relative.includes(":") || relative.split(/[\\/]/).includes("..")) throw invalid("请使用组内相对路径");
  const file = await resolveGroupPath(loaded, relative);
  const stat = await fs.stat(file);
  if (!stat.isFile() && !(slot === "profiling" && stat.isDirectory())) throw invalid("只有 Profiling 支持目录");
  if (slot === "log") {
    delete target.logP;
    delete target.logD;
  }
  if (slot === "logP" || slot === "logD") delete target.log;
  target[slot] = { path: relative, name: sanitizeDisplayName(relative) };
}

async function changeGroup(args, addOnly) {
  const { action, group } = args;
  if (!action || !group) throw invalid("请选择操作及数据组");
  if (action === "rename" && !args.name?.trim()) throw invalid("请填写新的数据组名称");
  if (!dataRoot()) throw new ToolError("missing_data_root", "请为独立工作台配置可写的 PAE_MCP_DATA_ROOT");
  const root = await fs.realpath(dataRoot());
  const name = args.name?.trim() || group;
  if (action === "create") {
    const directory = path.join(root, group);
    await fs.mkdir(directory, { mode: 0o700 });
    await atomicWrite(directory, "pae-group.json", JSON.stringify({ name }));
  } else {
    const loaded = await loadGroup(group, action === "restore");
    if (action === "rename") loaded.manifest.name = name;
    if (action === "archive") loaded.manifest.workbenchArchived = true;
    if (action === "restore") delete loaded.manifest.workbenchArchived;
    if (action === "mount" && addOnly) assertSourceAvailable(loaded, args.slot);
    if (action === "mount" || action === "unmount" || action === "reference") await updateMount(loaded, args);
    if (action !== "select") {
      const json = JSON.stringify(loaded.manifest, null, 2);
      if (Buffer.byteLength(json) > 262144) throw invalid("清单超出大小限制");
      await atomicWrite(loaded.dir, "pae-group.json", json);
    }
  }
  if (["create", "select", "restore"].includes(action)) await atomicWrite(root, ".pae-active-group", group);
  return getWorkbench();
}

let changes = Promise.resolve();
export function manageWorkbench(args, { addOnly = false } = {}) {
  const run = () => changeGroup(args, addOnly).catch(error => {
    if (error instanceof ToolError) throw error;
    if (error.code === "EEXIST") throw invalid("该组标识已存在，请换一个标识");
    throw new ToolError("workbench_write", "无法更新工作台，请检查数据根是否存在、可写并有足够空间");
  });
  changes = changes.then(run, run);
  return changes;
}
