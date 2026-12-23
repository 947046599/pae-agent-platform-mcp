#!/usr/bin/env node
import fsp from "node:fs/promises";
import path from "node:path";

const GROUP_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const FLAGS = new Set([
  "root", "group", "name", "description", "force", "profiling", "service-log",
  "log-p", "log-d", "plot", "stats", "host", "memory",
]);

function fail(message) {
  process.stderr.write(`prepare-group 失败：${message}\n`);
  process.exitCode = 1;
}

function parseArgs(argv) {
  const options = {};
  for (let i = 0; i < argv.length; i += 1) {
    const item = argv[i];
    if (!item.startsWith("--")) throw new Error(`无法识别的参数：${item}`);
    const name = item.slice(2);
    if (!FLAGS.has(name)) throw new Error(`未知选项：--${name}`);
    if (name === "force") {
      options.force = true;
      continue;
    }
    const value = argv[i + 1];
    if (value === undefined || value.startsWith("--")) throw new Error(`--${name} 缺少取值`);
    options[name] = value;
    i += 1;
  }
  return options;
}

function inside(base, target) {
  const rel = path.relative(base, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

async function copyInto(groupDir, source, targetRel) {
  const resolvedSource = path.resolve(source);
  let stat;
  try {
    stat = await fsp.stat(resolvedSource);
  } catch {
    throw new Error(`输入不存在或不可读：${path.basename(source)}`);
  }
  const destination = path.resolve(groupDir, targetRel);
  if (!inside(groupDir, destination)) throw new Error("目标路径超出数据组目录");
  await fsp.mkdir(path.dirname(destination), { recursive: true });
  await fsp.cp(resolvedSource, destination, { recursive: stat.isDirectory(), force: true });
  return {
    section: { path: targetRel.split(path.sep).join("/"), name: path.basename(resolvedSource) },
  };
}

async function buildManifest(groupDir, options) {
  const manifest = { name: options.name || options.group };
  if (options.description) manifest.description = options.description;
  if (options.profiling) {
    manifest.profiling = (await copyInto(groupDir, options.profiling, `profiling/${path.basename(options.profiling)}`)).section;
  }
  if (options["service-log"] && (options["log-p"] || options["log-d"])) {
    throw new Error("--service-log 与 --log-p/--log-d 不能同时使用");
  }
  if (Boolean(options["log-p"]) !== Boolean(options["log-d"])) {
    throw new Error("PD 分离需要同时提供 --log-p 和 --log-d");
  }
  if (options["service-log"] || options["log-p"]) {
    const serviceLog = {};
    if (options["service-log"]) {
      serviceLog.log = (await copyInto(groupDir, options["service-log"], `logs/${path.basename(options["service-log"])}`)).section;
    } else {
      serviceLog.logP = (await copyInto(groupDir, options["log-p"], `logs/${path.basename(options["log-p"])}`)).section;
      serviceLog.logD = (await copyInto(groupDir, options["log-d"], `logs/${path.basename(options["log-d"])}`)).section;
    }
    for (const key of ["plot", "stats"]) {
      if (!options[key]) continue;
      serviceLog[key] = (await copyInto(groupDir, options[key], `scheduler/${path.basename(options[key])}`)).section;
    }
    manifest.serviceLog = serviceLog;
  } else if (options.plot || options.stats) {
    throw new Error("--plot/--stats 需要同时提供 --service-log 或 --log-p/--log-d");
  }
  if (options.host) {
    manifest.host = (await copyInto(groupDir, options.host, `host/${path.basename(options.host)}`)).section;
  }
  if (options.memory) {
    let raw;
    try {
      raw = await fsp.readFile(path.resolve(options.memory), "utf8");
    } catch {
      throw new Error("memory 参数文件不存在或不可读");
    }
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new Error("memory 参数文件不是合法 JSON");
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("memory 参数文件必须是 JSON 对象");
    manifest.memory = parsed;
  }
  return manifest;
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (!options.root) throw new Error("缺少 --root（本地分析数据根）");
  if (!options.group) throw new Error("缺少 --group（数据组名）");
  if (!GROUP_RE.test(options.group)) throw new Error("数据组名只能由字母、数字、点、下划线和连字符组成");
  const root = path.resolve(options.root);
  await fsp.mkdir(root, { recursive: true });
  const groupDir = path.join(root, options.group);
  if (!inside(root, groupDir)) throw new Error("数据组目录超出数据根");
  const manifestPath = path.join(groupDir, "pae-group.json");
  if (!options.force) {
    try {
      await fsp.access(manifestPath);
      throw new Error("数据组清单已存在，确认覆盖请加 --force");
    } catch (error) {
      if (error && error.code !== "ENOENT") throw error;
    }
  }
  await fsp.mkdir(groupDir, { recursive: true });
  const manifest = await buildManifest(groupDir, options);
  await fsp.writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify({ ok: true, group: options.group, sections: Object.keys(manifest) })}\n`);
}

main().catch((error) => fail(error && error.message ? error.message : String(error)));
