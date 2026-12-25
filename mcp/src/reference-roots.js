import crypto from "node:crypto";
import fsp from "node:fs/promises";
import path from "node:path";
import { ToolError } from "./errors.js";

function inside(base, target) {
  const rel = path.relative(base, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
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

export async function listReferenceRoots({ includePaths = false } = {}) {
  const roots = [];
  const seen = new Set();
  for (const configured of configuredPaths()) {
    let real;
    try {
      real = await fsp.realpath(path.resolve(configured));
    } catch {
      throw new ToolError("missing_reference_root", "配置的引用根目录不存在或不可读取");
    }
    const stat = await fsp.stat(real);
    if (!stat.isDirectory()) throw new ToolError("invalid_reference_root", "引用根必须指向目录");
    const id = rootId(real);
    if (seen.has(id)) continue;
    seen.add(id);
    roots.push({
      id,
      name: path.basename(real) || "reference-root",
      ...(includePaths ? { path: real } : {}),
    });
  }
  return roots;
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
