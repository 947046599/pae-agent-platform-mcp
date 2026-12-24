import fs from "node:fs/promises";
import path from "node:path";
import { createWriteStream } from "node:fs";
import { pipeline } from "node:stream/promises";
import { randomUUID } from "node:crypto";
import { callTool } from "./server.js";
import { ToolError } from "./errors.js";
import { updateWorkbenchContext } from "./lib/workbench-context.js";
import { loadGroup } from "./groups.js";
import { slots, manageWorkbench, assertSourceAvailable } from "./tools/workbench.js";
import { validateArgs } from "./validate.js";
import { TOOLS } from "./tools/definitions.js";
import { renderWorkbenchMemory } from "./tools/memory-calculator.js";
import { renderWorkbenchScheduler } from "./tools/scheduler-simulator.js";
import { currentSchedulerTuning } from "./tools/scheduler-tuning.js";
import { renderWorkbenchWorkload } from "./tools/workload-analyzer.js";
import { renderWorkbenchHost } from "./tools/host-analyzer.js";
import { renderUsageGuide } from "./tools/usage-guide.js";
import { loadModelStructurePage, renderModelStructure, resolveModelStructure } from "./lib/model-structure.js";
import { getCommunityDailyDashboard } from "./lib/community.js";

const views = new Set(["get_overview", "get_host_context", "get_memory_context", "get_scheduler_context",
  "get_servicelog_context", "get_memory_calculator", "manage_workbench", "get_model_structure", "simulate_scheduler",
  "get_scheduler_simulator", "get_workload_analyzer", "get_host_analyzer", "get_usage_guide"]);
const invalid = message => new ToolError("invalid_argument", message);
const page = new URL("../runtime/workbench/", import.meta.url);

function safeName(value) {
  if (!value || value.length > 180 || /[<>:"/\\|?*\x00-\x1f]|[. ]$/.test(value) ||
      /^(con|aux|nul|prn|com\d|lpt\d)(\.|$)/i.test(value)) throw invalid("文件名包含不支持的字符");
  return value;
}

async function writeFolder(req, directory, readBody) {
  const bytes = await readBody(req, 256 * 1024 ** 2);
  const form = await new Response(bytes, { headers: { "content-type": req.headers["content-type"] } }).formData();
  let count = 0;
  for (const [relative, file] of form) {
    const parts = decodeURIComponent(relative).split("/").map(safeName);
    if (++count > 10000 || parts.length > 32 || !file.stream) throw invalid("目录文件过多或层级过深");
    const target = path.join(directory, ...parts);
    await fs.mkdir(path.dirname(target), { recursive: true });
    await pipeline(file.stream(), createWriteStream(target, { flags: "wx", mode: 0o600 }));
  }
  if (!count) throw invalid("所选目录为空");
}

async function upload(req, url, readBody) {
  const { group, slot, name, folder, add } = Object.fromEntries(url.searchParams);
  if (!group || !slots.includes(slot)) throw invalid("请选择数据组及数据类型");
  const size = Number(req.headers["content-length"]);
  if (!(size > 0 && size <= 1024 ** 3)) throw invalid("文件须非空且不超过 1 GiB");
  if (folder && slot !== "profiling") throw invalid("只有 Profiling 支持目录");
  const loaded = await loadGroup(group);
  const addOnly = add === "1";
  if (addOnly) assertSourceAvailable(loaded, slot);
  const id = "source-" + randomUUID();
  const directory = path.join(loaded.dir, id);
  const target = path.join(directory, safeName(name));
  await fs.mkdir(directory, { mode: 0o700 });
  if (folder) await writeFolder(req, target, readBody);
  else await pipeline(req, createWriteStream(target, { flags: "wx", mode: 0o600 }));
  return manageWorkbench({ action: "mount", group, slot, path: id + "/" + name }, { addOnly });
}

async function runView({ tool, args }) {
  if (!views.has(tool)) throw invalid("工作台不支持该操作");
  if (tool === "get_host_analyzer") {
    const schema = TOOLS.find(item => item.name === tool).inputSchema;
    return { ok: true, html: await renderWorkbenchHost(validateArgs(schema, args)) };
  }
  if (tool === "get_workload_analyzer") {
    const schema = TOOLS.find(item => item.name === tool).inputSchema;
    return { ok: true, html: await renderWorkbenchWorkload(validateArgs(schema, args)) };
  }
  if (tool === "get_scheduler_simulator") {
    const schema = TOOLS.find(item => item.name === tool).inputSchema;
    return { ok: true, ...await renderWorkbenchScheduler(validateArgs(schema, args)) };
  }
  if (tool === "get_memory_calculator") {
    const schema = TOOLS.find(item => item.name === tool).inputSchema;
    return { ok: true, html: await renderWorkbenchMemory(validateArgs(schema, args)) };
  }
  const { result, isError } = await callTool(tool, args);
  if (isError) return result;
  if (tool === "get_usage_guide") return { ok: true, html: await renderUsageGuide() };
  if (tool === "get_model_structure") {
    const source = await loadModelStructurePage();
    return { ok: true, html: renderModelStructure(source, resolveModelStructure(source.models, result.model, result.version)) };
  }
  return result;
}

async function renderView(body) {
  const request = JSON.parse(body.toString("utf8"));
  const result = await runView(request);
  if (request.context !== true || !result.html) return result;
  const script = await fs.readFile(new URL("page-context.js", page), "utf8");
  const bridge = "<script>" + script + "</script>";
  const html = /<\/body>/i.test(result.html) ? result.html.replace(/<\/body>/i, end => bridge + end) : result.html + bridge;
  return { ...result, html };
}

export async function workbenchRequest(req, res, url, {
  config,
  authorized,
  workbenchAuth,
  workbenchScope,
  sendJson,
  readBody,
}) {
  const route = url.pathname.slice("/workbench".length);
  const local = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i.test(req.headers.host || "");
  const origin = req.headers.origin;
  const same = ["https://", "http://"].some(scheme => origin === scheme + req.headers.host);
  if ((config.authMode === "none" && !local) || (origin && !same) || req.headers["sec-fetch-site"] === "cross-site" && route) {
    return sendJson(res, 403, { ok: false, message: "请从工作台同源访问" });
  }
  if ((!route || route === "/") && req.method === "GET") {
    const html = await fs.readFile(new URL("index.html", page), "utf8");
    const css = await fs.readFile(new URL("groups.css", page), "utf8");
    const context = await fs.readFile(new URL("context.js", page), "utf8");
    res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store",
      "content-security-policy": "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'",
      "referrer-policy": "no-referrer" });
    return res.end(html.replace("/*GROUPS*/", () => css).replace("/*WORKBENCH_CONTEXT*/", () => context));
  }
  if (route === "/session" && req.method === "POST") {
    try {
      const body = await readBody(req, 16 * 1024);
      const parsed = JSON.parse(body.toString("utf8"));
      const session = workbenchAuth?.issueSession(parsed?.ticket, workbenchScope);
      if (!session) {
        return sendJson(res, 401, {
          ok: false,
          code: "invalid_workbench_ticket",
          message: "工作台登录票据无效或已过期，请让 Agent 重新调用 get_workbench 获取链接",
        });
      }
      const secure = Boolean(req.socket?.encrypted)
        || String(req.headers["x-forwarded-proto"] || "").split(",")[0].trim().toLowerCase() === "https";
      return sendJson(res, 200, { ok: true }, {
        "set-cookie": workbenchAuth.sessionCookie(session, { secure }),
      });
    } catch {
      return sendJson(res, 400, { ok: false, message: "工作台登录请求不合法" });
    }
  }
  if (!authorized) return sendJson(res, 401, { ok: false, message: "请在本页输入 MCP 访问令牌" });
  try {
    if (route === "/state" && req.method === "GET") return sendJson(res, 200, (await callTool("get_workbench", {})).result);
    if (route === "/community" && req.method === "GET") {
      return sendJson(res, 200, await getCommunityDailyDashboard());
    }
    if (route === "/community/refresh" && req.method === "POST") {
      return sendJson(res, 200, await getCommunityDailyDashboard({ refresh: true }));
    }
    if (route === "/scheduler-tuning" && req.method === "GET") {
      const group = url.searchParams.get("group");
      if (!group) throw invalid("请选择要读取调优参数的数据组");
      const tuning = currentSchedulerTuning(await loadGroup(group));
      return sendJson(res, 200, { ok: true, revision: tuning?.revision ?? null });
    }
    if (route === "/upload" && req.method === "POST") return sendJson(res, 200, await upload(req, url, readBody));
    if (route === "/run" && req.method === "POST") return sendJson(res, 200, await renderView(await readBody(req, 65536)));
    if (route === "/context" && req.method === "POST") {
      const body = await readBody(req, 16 * 1024);
      return sendJson(res, 200, updateWorkbenchContext(JSON.parse(body.toString("utf8"))));
    }
    return sendJson(res, 404, { ok: false, message: "工作台地址无效" });
  } catch (error) {
    const message = error instanceof ToolError ? error.message : "无法处理请求，请检查文件大小、格式和数据根写入权限";
    return sendJson(res, 400, { ok: false, message });
  }
}
