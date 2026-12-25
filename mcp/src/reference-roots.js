import crypto from "node:crypto";
import fsp from "node:fs/promises";
import path from "node:path";
import { ToolError } from "./errors.js";

let selectedStore = null;
let selectedRoots = [];
let selectedLoaded = false;
let persistChain = Promise.resolve();

function inside(base, target) {
  const rel = path.relative(base, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

export function configureReferenceRootStore(filename) {
  selectedStore = filename ? path.resolve(filename) : null;
  selectedRoots = [];
  selectedLoaded = false;
  persistChain = Promise.resolve();
}

async function loadSelectedRoots() {
  if (selectedLoaded) return selectedRoots;
  selectedLoaded = true;
  if (!selectedStore) return selectedRoots;
  try {
    const value = JSON.parse(await fsp.readFile(selectedStore, "utf8"));
    selectedRoots = Array.isArray(value?.roots)
      ? value.roots.filter((item) => typeof item === "string" && item.trim()).map((item) => path.resolve(item))
      : [];
  } catch (error) {
    if (error.code !== "ENOENT") selectedRoots = [];
  }
  return selectedRoots;
}

function saveSelectedRoots() {
  if (!selectedStore) return Promise.resolve();
  persistChain = persistChain.then(async () => {
    await fsp.mkdir(path.dirname(selectedStore), { recursive: true });
    const temporary = `${selectedStore}.pending-${process.pid}-${Date.now()}`;
    await fsp.writeFile(temporary, JSON.stringify({ version: 1, roots: selectedRoots }, null, 2), { mode: 0o600 });
    await fsp.rename(temporary, selectedStore);
  });
  return persistChain;
}

function configuredPaths() {
  const raw = String(process.env.PAE_BRIDGE_REFERENCE_ROOTS || "").trim();
  if (!raw) return [];
  let values;
  if (raw.startsWith("[")) {
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) throw new Error();
      values = parsed;
    } catch {
      throw new ToolError("invalid_reference_roots", "PAE_BRIDGE_REFERENCE_ROOTS 不是合法的 JSON 路径数组");
    }
  } else {
    values = raw.split(path.delimiter);
  }
  return Array.from(new Set(values.map((item) => String(item || "").trim()).filter(Boolean)));
}

function rootId(realPath) {
  return crypto.createHash("sha256").update(realPath).digest("hex").slice(0, 16);
}

async function rootFromPath(configured, { strict = true } = {}) {
  let real;
  try {
    real = await fsp.realpath(path.resolve(configured));
  } catch {
    if (!strict) return null;
    throw new ToolError("missing_reference_root", "配置的引用根目录不存在或不可读取");
  }
  const stat = await fsp.stat(real);
  if (!stat.isDirectory()) {
    if (!strict) return null;
    throw new ToolError("invalid_reference_root", "引用根必须指向目录");
  }
  return {
    id: rootId(real),
    name: path.basename(real) || "reference-root",
    path: real,
  };
}

export async function listReferenceRoots({ includePaths = false } = {}) {
  const roots = [];
  const seen = new Set();
  const configured = [
    ...configuredPaths().map((item) => ({ item, strict: true })),
    ...(await loadSelectedRoots()).map((item) => ({ item, strict: false })),
  ];
  for (const { item, strict } of configured) {
    const root = await rootFromPath(item, { strict });
    if (!root || seen.has(root.id)) continue;
    seen.add(root.id);
    roots.push(includePaths ? root : { id: root.id, name: root.name });
  }
  return roots;
}

export async function authorizeReferenceRoot(selectedPath) {
  const root = await rootFromPath(selectedPath);
  const existing = (await listReferenceRoots({ includePaths: true })).find((item) => item.id === root.id);
  if (existing) return existing;
  const saved = await loadSelectedRoots();
  saved.push(root.path);
  await saveSelectedRoots();
  return root;
}

export async function findReferenceRoot(id) {
  const key = String(id || "").trim();
  if (!/^[a-f0-9]{16}$/.test(key)) return null;
  return (await listReferenceRoots({ includePaths: true })).find((root) => root.id === key) || null;
}

export async function resolveReferenceTarget(section) {
  const root = await findReferenceRoot(section?.root_id);
  if (!root) {
    throw new ToolError("reference_root_not_allowed", "引用的数据源不在数据桥授权的目录范围内");
  }
  const relative = String(section?.path || "").trim().replaceAll("\\", "/");
  if (!relative || path.posix.isAbsolute(relative) || relative.split("/").includes("..") || relative.includes("\0")) {
    throw new ToolError("invalid_argument", "引用路径必须是授权根目录内的相对路径");
  }
  const joined = path.resolve(root.path, ...relative.split("/").filter(Boolean));
  if (!inside(root.path, joined)) throw new ToolError("path_outside_root", "引用路径超出授权根目录");
  let real;
  try {
    real = await fsp.realpath(joined);
  } catch {
    throw new ToolError("missing_data", "引用的文件或目录不存在");
  }
  if (!inside(root.path, real)) throw new ToolError("path_outside_root", "引用路径通过符号链接超出授权根目录");
  const normalized = path.relative(root.path, real).split(path.sep).join("/") || ".";
  return { root, real, relative: normalized };
}

export function isReferenceSection(section) {
  return Boolean(section && typeof section === "object" && section.mode === "reference");
}
