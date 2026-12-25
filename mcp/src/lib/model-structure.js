import { readFile } from "node:fs/promises";
import vm from "node:vm";
import { ToolError } from "../errors.js";

const PAGE_ROOT = new URL("../../runtime/vllm-model-visualize/", import.meta.url);
const SCRIPT_TAG = /<script src="(vendor\/x6\.js|models\/[\w.-]+\.js|visualize\.js)"><\/script>/g;
const STYLE_TAG = '<link rel="stylesheet" href="visualize.css">';

let pagePromise;

function readAsset(name) {
  return readFile(new URL(name, PAGE_ROOT), "utf8");
}

async function loadPage() {
  const [template, style] = await Promise.all([readAsset("index.html"), readAsset("visualize.css")]);
  const scriptNames = Array.from(template.matchAll(SCRIPT_TAG), (match) => match[1]);
  const scripts = new Map(await Promise.all(scriptNames.map(async (name) => [name, await readAsset(name)])));
  const scope = vm.createContext({ window: {} });
  for (const [name, script] of scripts) {
    if (name.startsWith("models/")) vm.runInContext(script, scope, { filename: name });
  }
  const models = scope.window.PAE_VLLM_MODELS;
  const html = template
    .replace(STYLE_TAG, () => "<style>\n" + style.replace(/<\/style/gi, "<\\/style") + "\n</style>")
    .replace(SCRIPT_TAG, (_, name) => "<script>\n" + scripts.get(name).replace(/<\/script/gi, "<\\/script") + "\n</script>");
  if (!models?.length || !template.includes(STYLE_TAG) || !html.includes("<body>") ||
      !scripts.has("vendor/x6.js") || !scripts.has("visualize.js") ||
      /<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=/i.test(html)) {
    throw new Error("模型结构页缺少必要资源或包含未内联资源");
  }
  return { html, models };
}

export function loadModelStructurePage() {
  pagePromise ??= loadPage().catch(() => {
    pagePromise = undefined;
    throw new ToolError("model_structure_assets_unavailable", "无法加载模型结构页，请确认 MCP 安装包含完整的模型结构页资源");
  });
  return pagePromise;
}

function normalize(value) {
  return String(value ?? "").normalize("NFKC").toLowerCase().replace(/[\s._\-‐‑–—]+/gu, "");
}

function modelNames({ id, label }) {
  const grouped = /^([a-z]+)([\d.]+(?:\/[\d.]+)+)(-.+)$/i.exec(label);
  const variants = grouped
    ? grouped[2].split("/").map((version) => grouped[1] + version + grouped[3])
    : label.split(/\s+\/\s+/);
  const shortNames = variants.map((variant) => variant.replace(/-(?:Flash|Pro|A[\d.]+B)$/i, ""));
  return [id, label, ...variants, ...shortNames].map(normalize);
}

export function resolveModelStructure(models, name, version) {
  const modelName = normalize(name);
  if (!modelName) throw new ToolError("invalid_argument", "请提供要查看结构图的模型名");
  const direct = models.filter((model) => [model.id, model.label].map(normalize).includes(modelName));
  const matches = direct.length ? direct : models.filter((model) => modelNames(model).includes(modelName));
  if (matches.length !== 1) {
    const ambiguous = matches.length > 1;
    const options = ambiguous ? matches : models;
    throw new ToolError(
      ambiguous ? "model_structure_ambiguous" : "model_structure_not_found",
      ambiguous ? "模型名匹配到多个型号，请选择具体型号" : "模型结构页没有收录该模型，请选择已支持的型号",
      { models: Array.from(options, ({ id, label }) => ({ id, label })) },
    );
  }
  const [model] = matches;
  const selected = version == null ? model.versions[0] : model.versions.find((item) => item.id === version.trim());
  if (!selected) {
    throw new ToolError("model_structure_version_not_found", "该模型没有指定版本的结构图", {
      model: model.label,
      versions: Array.from(model.versions, (item) => item.id),
    });
  }
  return describeModelStructure(model, selected);
}

export function describeModelStructure(model, version) {
  const modelId = encodeURIComponent(model.id);
  const versionId = encodeURIComponent(version.id);
  return {
    model: model.label,
    modelId: model.id,
    version: version.id,
    uri: "pae://model-structure/" + modelId + "/" + versionId,
    filename: modelId + "-" + versionId + ".html",
    title: model.label + " " + version.id + " 模型结构图",
    mimeType: "text/html",
  };
}

export function renderModelStructure(page, structure) {
  const attr = (value) => value.replace(/[&"<>]/g, (char) => ({ "&": "&amp;", '"': "&quot;", "<": "&lt;", ">": "&gt;" })[char]);
  return page.html.replace("<body>", () =>
    '<body data-model="' + attr(structure.modelId) + '" data-version="' + attr(structure.version) + '">',
  );
}
