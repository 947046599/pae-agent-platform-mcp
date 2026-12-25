import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { gzip } from "node:zlib";
import { ToolError } from "../errors.js";
import { loadGroup } from "../groups.js";
import { openProfilingCsvs } from "../lib/profiling.js";
import { RUNTIME_ROOT } from "../lib/runtime.js";

const root = path.join(RUNTIME_ROOT, "workload-analysis");
const compress = promisify(gzip);
const pages = new Map();
const pageLifetime = 30 * 60 * 1000;
const pageLimit = 16;
const payloadLimit = 32 * 1024 * 1024;
const cacheLimit = 2 * payloadLimit;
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
  const empty = { group: loaded?.group ?? null, ranks: [] };
  if (!loaded?.manifest.profiling) return empty;
  const source = await openProfilingCsvs(loaded);
  const ranks = [];
  let encodedBytes = 0;
  for await (const { rank, buffer } of source.ranks) {
    const csv = buffer ? (await compress(buffer)).toString("base64") : null;
    encodedBytes += csv?.length ?? 0;
    if (encodedBytes > payloadLimit) {
      return { ...empty, warning: "当前挂载超出离线页面内嵌上限，请在此页直接导入原 Profiling 目录。" };
    }
    ranks.push({ ...rank, csv });
  }
  return { group: loaded.group, name: source.label, form: source.form, ranks };
}

async function inlinePage() {
  let html = await readFile(path.join(root, "index.html"), "utf8");
  const scripts = [...html.matchAll(/<script src="(js\/[\w.-]+\.js)"><\/script>/g)];
  const sources = await Promise.all(scripts.map(([, file]) => readFile(path.join(root, file), "utf8")));
  for (const [index, [tag]] of scripts.entries()) {
    html = html.replace(tag, () => `<script>${sources[index].replace(/<\/script/gi, "<\\/script")}</script>`);
  }
  return html;
}

function serialize(input) {
  return JSON.stringify(input).replaceAll("<", "\\u003c");
}

async function renderPage(payload) {
  template ??= await inlinePage();
  return template.replace("<!--WORKLOAD_INPUT-->", () => payload);
}

export async function renderWorkbenchWorkload(args) {
  return renderPage(serialize(await pageInput(args.group)));
}

export async function handleGetWorkloadAnalyzer(args) {
  const input = await pageInput(args.group);
  const payload = serialize(input);
  const size = Buffer.byteLength(payload);
  const now = Date.now();
  let storedBytes = 0;
  for (const [key, page] of pages) {
    if (page.expires <= now) pages.delete(key);
    else storedBytes += page.size;
  }
  while (pages.size && (pages.size >= pageLimit || storedBytes + size > cacheLimit)) {
    const oldest = pages.keys().next().value;
    storedBytes -= pages.get(oldest).size;
    pages.delete(oldest);
  }
  const uri = "pae://workload/" + randomUUID();
  const cards = input.ranks.filter(rank => rank.csv).length;
  pages.set(uri, { payload, size, expires: now + pageLifetime });
  return {
    ok: true, group: input.group, ready: cards > 0, cards, ...(input.warning ? { warning: input.warning } : {}),
    artifact: { uri, title: "AI负载分析", name: "workload.html", mimeType: "text/html" },
  };
}

export async function readWorkloadPage(uri) {
  const page = pages.get(uri);
  if (!page || page.expires <= Date.now()) return null;
  return renderPage(page.payload);
}
