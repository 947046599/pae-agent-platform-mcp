import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fsp from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { connectServer, callTool } from "./helpers.mjs";
import {
  HOST_FIXTURE_DIR, MCP_ROOT, PROFILING_ZIP, SCHEDULER_FIXTURE_DIR,
  makeTempRoot, removeTempRoot,
} from "./fixtures.mjs";

const execFileAsync = promisify(execFile);
const PREPARE_SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "scripts", "prepare-group.mjs");

const ORIGINAL_AGENT_TOOLS = [
  "get_overview", "get_module_breakdown", "get_hot_ops", "search_ops", "compare_chunks",
  "list_cards", "get_comm", "compare_cards", "compare_card_chunks", "get_op_instances",
  "align_op", "get_host_apis", "search_host_apis", "compare_host_apis",
  "get_memory_context", "estimate_memory", "get_servicelog_context", "get_scheduler_context",
  "simulate_scheduler", "get_host_context", "search_community_prs", "refresh_community_daily",
  "list_skills", "activate_skill", "read_skill_file", "skill_detect",
];

test("tools/list 覆盖原 Agent 全部领域能力，且不暴露宿主通用联网工具", async () => {
  const root = await makeTempRoot();
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const listed = await client.listTools();
    const names = listed.tools.map((tool) => tool.name);
    for (const required of ORIGINAL_AGENT_TOOLS) {
      assert.ok(names.includes(required), `缺少工具 ${required}`);
    }
    assert.ok(names.includes("list_data_groups"));
    for (const required of [
      "pair_web_session", "get_web_context", "get_workbench_mounts", "bind_web_group", "locate_web",
      "apply_scheduler_params", "apply_memory_params",
    ]) {
      assert.ok(names.includes(required), `缺少网页联动工具 ${required}`);
    }
    assert.equal(names.includes("fetch_url"), false);
    assert.equal(names.includes("read_fetch"), false);
    assert.equal(names.includes("get_stats"), false);
    for (const tool of listed.tools) {
      assert.ok(tool.description && tool.description.length > 10, `${tool.name} 缺少说明`);
      assert.equal(tool.inputSchema.type, "object", `${tool.name} inputSchema 应为对象`);
    }
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("平台界面查询明确要求使用 MCP 上下文工具且禁止浏览器操作", async () => {
  const { client, transport } = await connectServer();
  try {
    const instructions = client.getInstructions();
    assert.match(instructions, /平台.*界面.*get_workbench_context/);
    assert.match(instructions, /禁止.*浏览器|不得.*浏览器/);
    assert.match(instructions, /activate_skill/);
    assert.match(instructions, /skill_not_activated/);

    const listed = await client.listTools();
    const workbenchContext = listed.tools.find((tool) => tool.name === "get_workbench_context");
    const webContext = listed.tools.find((tool) => tool.name === "get_web_context");
    assert.ok(workbenchContext, "缺少 get_workbench_context");
    assert.ok(webContext, "缺少 get_web_context");
    assert.match(workbenchContext.description, /当前界面/);
    assert.match(workbenchContext.description, /禁止.*浏览器|不要.*浏览器/);
    assert.match(webContext.description, /当前界面/);
    assert.match(webContext.description, /禁止.*浏览器|不要.*浏览器/);
    const estimateMemory = listed.tools.find((tool) => tool.name === "estimate_memory");
    assert.match(estimateMemory.description, /kv-calculator/);
    assert.match(estimateMemory.description, /激活/);
  } finally {
    await transport.close();
  }
});

test("prepare-group 脚本从本机原始文件建立数据组，工具即可读取", fixtureOptions.profilingAndScheduler, async () => {
  const root = await makeTempRoot();
  const sourceDir = await makeTempRoot();
  try {
    const memoryPath = path.join(sourceDir, "memory.json");
    await fsp.writeFile(memoryPath, JSON.stringify({ model: "Qwen3-32B" }), "utf8");
    await execFileAsync(process.execPath, [
      PREPARE_SCRIPT,
      "--root", root,
      "--group", "prepared",
      "--profiling", PROFILING_ZIP,
      "--service-log", path.join(SCHEDULER_FIXTURE_DIR, "log2.log"),
      "--plot", path.join(SCHEDULER_FIXTURE_DIR, "gsm8kdataset_plot.html"),
      "--stats", path.join(SCHEDULER_FIXTURE_DIR, "aisbench.log"),
      "--host", path.join(HOST_FIXTURE_DIR, "sample.ftrace"),
      "--memory", memoryPath,
    ], { cwd: MCP_ROOT });
    const manifest = JSON.parse(await fsp.readFile(path.join(root, "prepared", "pae-group.json"), "utf8"));
    assert.equal(manifest.profiling.name.endsWith(".zip"), true);
    assert.equal(manifest.serviceLog.plot.name, "gsm8kdataset_plot.html");
    assert.equal(manifest.host.name, "sample.ftrace");
    assert.equal(manifest.memory.model, "Qwen3-32B");

    const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "prepared" } });
    try {
      const overview = await callTool(client, "get_overview", {});
      assert.equal(overview.result.isError, undefined, overview.text);
      assert.equal(overview.data.model, "GLM5.1");
      const scheduler = await callTool(client, "simulate_scheduler", {});
      assert.equal(scheduler.result.isError, undefined, scheduler.text);
      assert.equal(scheduler.data.params.mnbt, 4096);
      const host = await callTool(client, "get_host_context", {});
      assert.equal(host.result.isError, undefined, host.text);
    } finally {
      await transport.close();
    }

    const again = await execFileAsync(process.execPath, [
      PREPARE_SCRIPT, "--root", root, "--group", "prepared", "--host", path.join(HOST_FIXTURE_DIR, "sample.ftrace"),
    ], { cwd: MCP_ROOT }).then(() => null, (error) => error);
    assert.ok(again, "已存在的数据组清单不应被静默覆盖");
    assert.match(again.stderr, /已存在/);
    assert.equal(/at .*prepare-group\.mjs/.test(again.stderr), false, "错误输出不应包含堆栈");
  } finally {
    await removeTempRoot(root);
    await removeTempRoot(sourceDir);
  }
});
