import { ToolError } from "../errors.js";
import { loadGroup } from "../groups.js";
import { buildHostContext } from "../lib/host.js";

function sanitize(value) {
  if (typeof value === "string") return value.replace(/[A-Za-z]:\\[^\s"']*|\/(?:Users|home|tmp)\/[^\s"']*/g, "<本地路径>");
  if (Array.isArray(value)) return value.map(sanitize);
  if (value && typeof value === "object") {
    const out = {};
    for (const [key, item] of Object.entries(value)) out[key] = sanitize(item);
    return out;
  }
  return value;
}

export async function handlerGetHostContext(args) {
  const loaded = await loadGroup(args.group);
  if (!loaded.manifest.host) {
    throw new ToolError("missing_data", "该数据组未挂载 Host trace（清单缺少 host 配置）");
  }
  const context = await buildHostContext(loaded);
  return sanitize(context);
}
