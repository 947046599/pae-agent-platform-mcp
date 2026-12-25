import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";
import {
  addHostGroup,
  addProfilingZip,
  addSchedulerGroup,
  makeTempRoot,
  removeTempRoot,
  writeManifest,
} from "./fixtures.mjs";

test("技能发现与激活：激活后返回正文、工具与参考材料", async () => {
  const { client, transport } = await connectServer();
  try {
    const listed = await callTool(client, "list_skills", {});
    assert.equal(listed.result.isError, undefined, listed.text);
    assert.equal(listed.data.ok, true);
    const ids = listed.data.items.map((item) => item.id);
    assert.deepEqual(listed.data.active_skills, []);
    for (const id of ["profiling-query", "kv-calculator", "vllm-scheduler", "host-analysis", "usage-guide", "community-daily", "web-fetch"]) {
      assert.ok(ids.includes(id), `缺少 Skill ${id}`);
    }
    const byId = Object.fromEntries(listed.data.items.map((item) => [item.id, item]));
    assert.ok(byId["kv-calculator"].tools.includes("get_memory_calculator"));
    assert.ok(byId["kv-calculator"].tools.includes("apply_memory_params"));
    assert.ok(byId["vllm-scheduler"].tools.includes("get_scheduler_simulator"));
    assert.ok(byId["vllm-scheduler"].tools.includes("apply_scheduler_params"));
    assert.ok(byId["profiling-query"].tools.includes("get_workload_analyzer"));
    assert.ok(byId["host-analysis"].tools.includes("get_host_analyzer"));
    assert.ok(byId["usage-guide"].tools.includes("get_usage_guide"));
    const webFetch = listed.data.items.find((item) => item.id === "web-fetch");
    assert.deepEqual(webFetch.hostProvidedTools.sort(), ["fetch_url", "read_fetch"]);
    assert.deepEqual(webFetch.tools, []);
    assert.match(listed.data.note, /activate_skill/);

    const activated = await callTool(client, "activate_skill", { id: "profiling-query" });
    assert.equal(activated.result.isError, undefined, activated.text);
    assert.equal(activated.data.requiresActivation, true);
    assert.equal(activated.data.sessionActivated, true);
    assert.deepEqual(activated.data.active_skills, ["profiling-query"]);
    assert.ok(activated.data.body.length > 0);
    assert.ok(activated.data.serverTools.includes("get_overview"));
    assert.ok(activated.data.serverTools.includes("get_host_apis"));
    assert.ok(activated.data.references.some((item) => item.path === "references/query.md"));

    const material = await callTool(client, "read_skill_file", { id: "profiling-query", path: "references/query.md" });
    assert.equal(material.result.isError, undefined, material.text);
    assert.ok(material.data.body.length > 0);
    assert.equal(material.data.path, "references/query.md");

    const webActivated = await callTool(client, "activate_skill", { id: "web-fetch" });
    assert.equal(webActivated.result.isError, undefined, webActivated.text);
    assert.deepEqual(webActivated.data.serverTools, []);
    assert.deepEqual(webActivated.data.hostProvidedTools.sort(), ["fetch_url", "read_fetch"]);
    assert.match(webActivated.data.mappingNote, /宿主/);

    const unknown = await callTool(client, "activate_skill", { id: "no-such-skill" });
    assert.equal(unknown.result.isError, true);
    assert.equal(unknown.data.error.code, "missing_skill");

    const missingFile = await callTool(client, "read_skill_file", { id: "profiling-query", path: "references/nope.md" });
    assert.equal(missingFile.result.isError, true);
    assert.equal(missingFile.data.error.code, "missing_skill_file");
  } finally {
    await transport.close();
  }
});

test("技能参考材料拒绝路径穿越和非 references 路径", async () => {
  const { client, transport } = await connectServer();
  try {
    const traversal = await callTool(client, "read_skill_file", { id: "profiling-query", path: "references/../SKILL.md" });
    assert.equal(traversal.result.isError, true);
    assert.equal(traversal.data.error.code, "invalid_argument");
    const rootFile = await callTool(client, "read_skill_file", { id: "profiling-query", path: "SKILL.md" });
    assert.equal(rootFile.result.isError, true);
    assert.equal(rootFile.data.error.code, "invalid_argument");
    const backslash = await callTool(client, "read_skill_file", { id: "profiling-query", path: "references\\query.md" });
    assert.equal(backslash.result.isError, true);
    assert.equal(backslash.data.error.code, "invalid_argument");
    const badId = await callTool(client, "activate_skill", { id: "../kv-calculator" });
    assert.equal(badId.result.isError, true);
    assert.equal(badId.data.error.code, "invalid_argument");
  } finally {
    await transport.close();
  }
});

test("skill_detect 按已挂载数据识别可用域与工具", fixtureOptions.profilingAndScheduler, async () => {
  const root = await makeTempRoot();
  await addProfilingZip(root, "profiling");
  await addSchedulerGroup(root, "scheduler", { mode: "colocated" });
  await addHostGroupFor(root, "host");
  await writeManifest(root, "empty", { name: "空组" });
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  try {
    const prof = await callTool(client, "skill_detect", { skill_id: "profiling-query", group: "profiling" });
    assert.equal(prof.result.isError, undefined, prof.text);
    assert.equal(prof.data.ok, true);
    assert.deepEqual(prof.data.domains, ["profiling"]);
    assert.equal(prof.data.mounted.profiling, true);
    assert.equal(prof.data.ready, true);
    assert.ok(prof.data.availableTools.includes("get_overview"));
    assert.equal(prof.data.page, undefined);
    assert.equal(prof.data.hint, undefined);

    const scheduler = await callTool(client, "skill_detect", { skill_id: "vllm-scheduler", group: "scheduler" });
    assert.equal(scheduler.data.mounted.serviceLog, true);
    assert.equal(scheduler.data.ready, true);
    assert.ok(scheduler.data.availableTools.includes("simulate_scheduler"));

    const host = await callTool(client, "skill_detect", { skill_id: "host-analysis", group: "host" });
    assert.equal(host.data.mounted.host, true);
    assert.equal(host.data.ready, true);
    assert.ok(host.data.availableTools.includes("get_host_context"));

    const community = await callTool(client, "skill_detect", { skill_id: "community-daily", group: "empty" });
    assert.deepEqual(community.data.domains, []);
    assert.equal(community.data.ready, true);
    assert.ok(community.data.availableTools.includes("search_community_prs"));
    assert.ok(community.data.availableTools.includes("refresh_community_daily"));

    const memory = await callTool(client, "skill_detect", { skill_id: "kv-calculator", group: "profiling" });
    assert.equal(memory.data.ready, true);
    assert.ok(memory.data.matchedDomains.includes("profiling"));
    assert.ok(memory.data.availableTools.includes("estimate_memory"));

    const missingData = await callTool(client, "skill_detect", { skill_id: "profiling-query", group: "empty" });
    assert.equal(missingData.result.isError, undefined, missingData.text);
    assert.equal(missingData.data.ready, false);
    assert.deepEqual(missingData.data.missingDomains, ["profiling"]);

    const usage = await callTool(client, "skill_detect", { skill_id: "usage-guide", group: "empty" });
    assert.equal(usage.data.ready, true);

    const unknown = await callTool(client, "skill_detect", { skill_id: "nope", group: "empty" });
    assert.equal(unknown.result.isError, true);
    assert.equal(unknown.data.error.code, "missing_skill");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("没有数据根时 skill_detect 仍可返回技能说明与未挂载提示", async () => {
  const { client, transport } = await connectServer();
  try {
    const memory = await callTool(client, "skill_detect", { skill_id: "kv-calculator" });
    assert.equal(memory.result.isError, undefined, memory.text);
    assert.equal(memory.data.ready, true);
    assert.equal(memory.data.mounted, null);
    assert.match(memory.data.note, /未找到可用的数据组/);
    assert.ok(memory.data.tools.includes("estimate_memory"));

    const prof = await callTool(client, "skill_detect", { skill_id: "profiling-query" });
    assert.equal(prof.data.ready, false);
  } finally {
    await transport.close();
  }
});

async function addHostGroupFor(root, group) {
  await addHostGroup(root, group, "sample.ftrace");
}
