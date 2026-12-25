import { readFile } from "node:fs/promises";
import path from "node:path";
import { RUNTIME_ROOT } from "../lib/runtime.js";

const root = path.join(RUNTIME_ROOT, "guide");
export const USAGE_GUIDE = Object.freeze({
  uri: "pae://guide/usage", name: "usage-guide.html", title: "使用说明和案例", mimeType: "text/html",
});
let page;

async function inlineGuide() {
  const [html, css] = await Promise.all([
    readFile(path.join(root, "index.html"), "utf8"),
    readFile(path.join(root, "guide.css"), "utf8"),
  ]);
  const imagePaths = [...new Set([...html.matchAll(/src="(img\/[a-z0-9-]+\.png)"/g)].map(([, file]) => file))];
  const images = new Map(await Promise.all(imagePaths.map(async file => {
    const image = await readFile(path.join(root, file));
    return [file, `data:image/png;base64,${image.toString("base64")}`];
  })));
  return html.replace('<link rel="stylesheet" href="guide.css">', () => `<style>${css}</style>`)
    .replace(/src="(img\/[a-z0-9-]+\.png)"/g, (_, file) => `src="${images.get(file)}"`);
}

export async function renderUsageGuide() {
  page ??= await inlineGuide();
  return page;
}

export function handleGetUsageGuide() {
  return { ok: true, artifact: USAGE_GUIDE };
}
