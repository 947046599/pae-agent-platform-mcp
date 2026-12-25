import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { ToolError } from "../errors.js";
import { loadGroup, sanitizeDisplayName } from "../groups.js";
import { buildHostAnalysis } from "../lib/host.js";
import { RUNTIME_ROOT } from "../lib/runtime.js";

const root = path.join(RUNTIME_ROOT, "host-analysis");
const pages = new Map();
let template;

async function optionalGroup(group) {
  try {
    return await loadGroup(group);
  } catch (error) {
    if (!group && error instanceof ToolError && ["missing_group", "missing_data_root"].includes(error.code)) return null;
    throw error;
  }
}

async function pageInput(group) {
  const loaded = await optionalGroup(group);
  const input = { group: loaded?.group ?? null, result: null };
  if (!loaded?.manifest.host) return input;
  try {
    const result = await buildHostAnalysis(loaded, { timeline: true });
    return { ...input, result: { ...result, file: sanitizeDisplayName(result.file) } };
  } catch (error) {
    if (!(error instanceof ToolError) || !["host_parse_failed", "input_too_large"].includes(error.code)) throw error;
    return { ...input, warning: error.message };
  }
}

async function inlinePage() {
  let html = await readFile(path.join(root, "index.html"), "utf8");
  const assets = [...html.matchAll(/<script src="(js\/[a-z]+\.js)"><\/script>|<link rel="stylesheet" href="(assets\/style\.css)">/g)];
  const sources = await Promise.all(assets.map(([, js, css]) => readFile(path.join(root, js || css), "utf8")));
  for (const [index, [tag, js]] of assets.entries()) {
    const source = sources[index];
    html = html.replace(tag, () => js
      ? `<script>${source.replace(/<\/script/gi, "<\\/script")}</script>`
      : `<style>${source}</style>`);
  }
  return html;
}

async function pageData(group) {
  let input = await pageInput(group);
  let payload = JSON.stringify(input).replaceAll("<", "\\u003c");
  if (Buffer.byteLength(payload) > 8 * 1024 * 1024) {
    input = { group: input.group, result: null, warning: "统计超出独立页面内嵌上限，可在本页直接打开原始 Host 文件。" };
    payload = JSON.stringify(input);
  }
  return { input, payload };
}

async function renderPage(payload) {
  template ??= await inlinePage();
  return template.replace("<!--HOST_INPUT-->", () => payload);
}

export async function renderWorkbenchHost(args) {
  return renderPage((await pageData(args.group)).payload);
}

export async function handleGetHostAnalyzer(args) {
  const { input, payload } = await pageData(args.group);
  const uri = "pae://host/" + randomUUID();
  const now = Date.now();
  for (const [key, page] of pages) if (page.expires <= now) pages.delete(key);
  if (pages.size >= 16) pages.delete(pages.keys().next().value);
  pages.set(uri, { payload, expires: now + 30 * 60 * 1000 });
  return {
    ok: true, group: input.group, ready: Boolean(input.result?.threads.length),
    threadCount: input.result?.threads.length ?? 0,
    ...(input.warning ? { warning: input.warning } : {}),
    artifact: { uri, title: "Host分析", name: "host.html", mimeType: "text/html" },
  };
}

export async function readHostPage(uri) {
  const page = pages.get(uri);
  if (!page || page.expires <= Date.now()) return null;
  return renderPage(page.payload);
}
