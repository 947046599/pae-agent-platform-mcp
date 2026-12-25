import { spawnSync } from "node:child_process";
import fsp from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const MCP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SKIP_DIRS = new Set(["node_modules", ".git"]);
const failures = [];

async function collectFiles(dir, out) {
  const entries = await fsp.readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) await collectFiles(full, out);
    else if (entry.isFile() && (entry.name.endsWith(".js") || entry.name.endsWith(".mjs"))) out.push(full);
  }
}

function checkSyntax(file) {
  const result = spawnSync(process.execPath, ["--check", file], { encoding: "utf8" });
  if (result.status !== 0) {
    failures.push(`语法检查失败 ${path.relative(MCP_ROOT, file)}: ${String(result.stderr || "").split("\n")[0]}`);
  }
}

async function checkStdoutHygiene(file) {
  const relative = path.relative(MCP_ROOT, file);
  if (!relative.startsWith("src") && !relative.startsWith("bin")) return;
  const text = await fsp.readFile(file, "utf8");
  if (/console\.(log|info|warn|error|debug)\s*\(/.test(text)) {
    failures.push(`${relative} 不应使用 console 输出（日志请走 stderr）`);
  }
  if (/process\.stdout\.write/.test(text)) {
    failures.push(`${relative} 不应写 stdout`);
  }
}

async function checkDependencyLock() {
  const pkg = JSON.parse(await fsp.readFile(path.join(MCP_ROOT, "package.json"), "utf8"));
  if (pkg.dependencies?.["@modelcontextprotocol/sdk"] !== "1.32.2") {
    failures.push(`@modelcontextprotocol/sdk 必须锁定为 1.32.2`);
  }
  const lock = JSON.parse(await fsp.readFile(path.join(MCP_ROOT, "package-lock.json"), "utf8"));
  const locked = lock.packages?.["node_modules/@modelcontextprotocol/sdk"]?.version;
  if (locked !== "1.32.2") {
    failures.push(`package-lock.json 中的 SDK 版本不是 1.32.2`);
  }
}

async function checkToolHandlers() {
  const { TOOLS } = await import(pathToFileURL(path.join(MCP_ROOT, "src", "tools", "definitions.js")).href);
  const { HANDLERS } = await import(pathToFileURL(path.join(MCP_ROOT, "src", "tools", "handlers.js")).href);
  const names = new Set();
  for (const tool of TOOLS) {
    if (names.has(tool.name)) failures.push(`工具名重复：${tool.name}`);
    names.add(tool.name);
    if (typeof HANDLERS[tool.name] !== "function") failures.push(`工具 ${tool.name} 没有注册 handler`);
  }
  for (const name of Object.keys(HANDLERS)) {
    if (!names.has(name)) failures.push(`handler ${name} 没有对应的工具定义`);
  }
}

const files = [];
await collectFiles(MCP_ROOT, files);
for (const file of files) checkSyntax(file);
for (const file of files) await checkStdoutHygiene(file);
await checkDependencyLock();
await checkToolHandlers();

if (failures.length > 0) {
  for (const message of failures) process.stderr.write(`${message}\n`);
  process.exitCode = 1;
} else {
  process.stdout.write(`lint 通过：检查了 ${files.length} 个 JS 文件、依赖锁与工具注册表\n`);
}
