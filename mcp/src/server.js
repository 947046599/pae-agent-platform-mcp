import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { errorResult, safeErrorMessage, ToolError } from "./errors.js";
import { validateArgs } from "./validate.js";
import { TOOLS } from "./tools/definitions.js";
import { HANDLERS } from "./tools/handlers.js";
import { injectWebContext } from "./lib/web-context.js";
import { workbenchAnalysisSnapshot } from "./lib/workbench-context.js";
import { registerModelStructureResources } from "./tools/model-structure.js";
import { requiredSkillForTool, TOOL_SKILL_REQUIREMENTS } from "./tools/skill-routing.js";

const toolByName = new Map(TOOLS.map((tool) => [tool.name, tool]));
const publishedTools = TOOLS.map((tool) => {
  const skill = TOOL_SKILL_REQUIREMENTS[tool.name];
  return skill
    ? { ...tool, description: `${tool.description} 需先激活 Skill：${skill}。` }
    : tool;
});
const workbenchReadPages = new Map([
  ["get_memory_context", "kv-calculator"], ["get_scheduler_context", "vllm-scheduler"], ["get_host_context", "host-analysis"],
]);
const workbenchDefaultPages = new Map([
  ["estimate_memory", "kv-calculator"],
  ["simulate_scheduler", "vllm-scheduler"],
]);
const trackedContextTools = new Set(Object.keys(TOOL_SKILL_REQUIREMENTS));

function logError(context, error) {
  const code = error instanceof ToolError ? error.code : "internal_error";
  process.stderr.write(`pae-mcp error context=${context} code=${code} message=${safeErrorMessage(error)}\n`);
}

export async function callTool(name, rawArgs) {
  const tool = toolByName.get(name);
  if (!tool) {
    const error = new ToolError("unknown_tool", `未知工具：${name}`);
    return { isError: true, ...errorResult(error) };
  }
  try {
    const validated = validateArgs(tool.inputSchema, rawArgs);
    const readPage = workbenchReadPages.get(name);
    const page = readPage || workbenchDefaultPages.get(name);
    const snapshot = page && workbenchAnalysisSnapshot(page, {
      allowBackground: true,
      expectedGroup: validated.group,
    });
    if (snapshot && readPage && name !== "get_memory_context") {
      if (name === "get_scheduler_context") snapshot.metrics = snapshot.result;
      return { isError: false, result: snapshot };
    }
    const args = readPage && snapshot?.status === "live"
      ? validated
      : await injectWebContext(name, validated);
    if (snapshot && !args.__webMemory) args.__workbenchContext = snapshot;
    const handler = HANDLERS[name];
    if (!handler) throw new ToolError("not_implemented", `工具 ${name} 尚未实现`);
    const result = await handler(args);
    return { isError: false, result };
  } catch (error) {
    logError(name, error);
    const mapped = errorResult(error);
    if (!(error instanceof ToolError)) {
      mapped.result.error.message = safeErrorMessage(error);
    }
    return { isError: true, ...mapped };
  }
}

function toCallResult(outcome) {
  const payload = outcome.result;
  const content = [{ type: "text", text: JSON.stringify(payload) }];
  if (payload.artifact) {
    const { uri, name, title, mimeType } = payload.artifact;
    content.push({ type: "resource_link", uri, name, title, mimeType });
  }
  return {
    content,
    structuredContent: payload,
    ...(outcome.isError ? { isError: true } : {}),
  };
}

export function createServer(workbenchUrl, options = {}) {
  const executeTool = options.executeTool || callTool;
  const resolveWorkbenchUrl = options.resolveWorkbenchUrl || (() => workbenchUrl);
  const activeSkills = new Set();
  let lastContextVersion = null;

  async function readAnalysisContext() {
    const contextOutcome = await executeTool("get_analysis_context", {});
    if (contextOutcome?.isError) {
      return {
        ok: false,
        status: "unavailable",
        context_version: null,
        captured_at: new Date().toISOString(),
        skills: { active: [...activeSkills], available: [], recommended: [] },
        warnings: ["当前分析上下文不可用"],
      };
    }
    const context = contextOutcome?.result || {};
    return {
      ...context,
      skills: {
        ...(context.skills || {}),
        active: [...activeSkills],
      },
    };
  }

  function attachAnalysisContext(outcome, context) {
    if (!outcome.result || typeof outcome.result !== "object") return outcome;
    const version = context.context_version || null;
    if (!version) {
      return {
        ...outcome,
        result: {
          ...outcome.result,
          context_meta: { context_version: null, status: context.status || "unavailable", age_ms: null },
        },
      };
    }
    if (version !== lastContextVersion) {
      lastContextVersion = version;
      return { ...outcome, result: { ...outcome.result, analysis_context: context } };
    }
    return {
      ...outcome,
      result: {
        ...outcome.result,
        context_meta: {
          context_version: version,
          status: context.status,
          age_ms: context.age_ms,
        },
      },
    };
  }
  const instructions =
    "PAE 分析 MCP。用户询问本平台、工作台或分析页面的当前界面、所在页面、页面状态、界面内容、刚改的参数或结果时，必须先调用 get_workbench_context；读取平台界面只使用 MCP 工具，禁止调用浏览器自动化、Computer Use 或桌面操作。上下文不可用时直接说明，并用 get_workbench 获取工作台入口，不要改用浏览器读取。已配对的原平台界面使用 get_web_context。"
    + "领域任务必须先走 Skill：已明确对应 Skill 时直接 activate_skill(id)，不确定时先 list_skills；显存/KV 用 kv-calculator，调度用 vllm-scheduler，"
    + "Profiling/负载分析用 profiling-query，Host 用 host-analysis，社区日报用 community-daily，使用说明用 usage-guide。"
    + "Skill 激活状态按当前 MCP 会话隔离；领域工具在对应 Skill 激活前会返回 skill_not_activated，必须激活后重试，不得绕过。"
    + "activate_skill 会同时返回当前 analysis_context；领域工具会自动使用当前页面、数据组和选择项，显式参数始终优先。"
    + "工具结果中的 analysis_context 表示上下文版本发生变化并已注入新上下文，context_meta 表示版本未变化。"
    + "用户明确询问当前页面状态、切换页面或数据组，或需要主动刷新时调用 get_analysis_context。"
    + "问「数据组里有什么 / 挂了哪些文件」时调用 get_workbench_mounts（即使数据根未登记，只要网页持有挂载信息就能返回清单与本地登记状态）。"
    + "问某个模型的结构、网络层或前向算子路径，直接调用 get_model_structure；无需数据根或网页配对。返回 text/html 资源链接，可经 resources/read 读取独立 HTML。"
    + "独立工作台使用 get_workbench 获得访问链接和当前挂载，manage_workbench 管理组，无需配对。"
    + "指定模型与芯片询问推理显存或 KV 容量，调用 get_memory_calculator 并读取 HTML 展示，无需网页配对。"
    + "独立 MCP 工作台中，用户要求调参降低首 token 时延或每 token 时延时，直接调用 optimize_scheduler({objective:\"ttft\" 或 \"tpot\",apply:true})，一次得到同负载对比并应用。不需要逐个试算或配对。只问如何优化时，省略 apply。报告 TTFT、TPOT 和吞吐，并明确是仿真。"
    + "需要交互式调度仿真、图表或基线对比时，调用 get_scheduler_simulator 并读取独立 HTML。"
    + "需要交互式负载分析、Profiling 分层结构或算子时间线时，调用 get_workload_analyzer 并读取独立 HTML。"
    + "需要交互式 Host 线程统计或 CPU 调度时间线时，调用 get_host_analyzer 并读取独立 HTML。"
    + "需要工作台的使用说明和图文案例时，调用 get_usage_guide 并读取 HTML。"
    + "试算与正式应用分离：simulate_scheduler / estimate_memory 只做本地 what-if、不改网页表单；"
    + "要让网页写入准确值并重新仿真，用 apply_scheduler_params / apply_memory_params，回执含实际应用值、done、preempts 与带单位 s 的 TTFT/TPOT 均值及 p50/p90/p99 尾延迟。"
    + "显存结果的 concurrency 区统一使用明确字段：effective_total / effective_per_rank 是受 KV 容量与 max_num_seqs 共同约束的总/每 rank 有效并发；"
    + "memory_total / memory_per_rank 是 KV 容量口径；max_num_seqs_total / max_num_seqs_per_rank 是配置上限；"
    + "旧字段 effective、memory、max_num_seqs 只作为对应 total 的兼容别名。concurrency.vllm / max_model_len_vllm 只是 vLLM 参考口径，不是有效上限。"
    + "独立工作台上下文返回 live 代表可见页面，background 是后台快照，unavailable 表示没有当前状态。用户明确指定数据组时按其指定分析。";
  const server = new Server(
    { name: "pae-mcp", version: "1.0.0" },
    { capabilities: { tools: { listChanged: false }, resources: {} }, instructions },
  );
  registerModelStructureResources(server, options.readResource);
  server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: publishedTools }));
  server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args } = request.params || {};
    const requiredSkill = requiredSkillForTool(name, args);
    if (requiredSkill && !activeSkills.has(requiredSkill)) {
      const error = new ToolError(
        "skill_not_activated",
        `调用 ${name} 前请先激活 Skill：${requiredSkill}`,
        {
          required_skill: requiredSkill,
          active_skills: [...activeSkills],
          next: { tool: "activate_skill", arguments: { id: requiredSkill } },
        },
      );
      return toCallResult(errorResult(error));
    }
    let outcome = await executeTool(name, args);
    if (name === "activate_skill" && !outcome.isError) {
      const skillId = outcome.result?.id || args?.id;
      if (skillId) activeSkills.add(skillId);
      const analysisContext = await readAnalysisContext();
      if (analysisContext.context_version) lastContextVersion = analysisContext.context_version;
      outcome = {
        ...outcome,
        result: {
          ...outcome.result,
          sessionActivated: true,
          active_skills: [...activeSkills],
          analysis_context: analysisContext,
        },
      };
    }
    if (name === "get_analysis_context" && !outcome.isError) {
      const analysisContext = {
        ...outcome.result,
        skills: {
          ...(outcome.result?.skills || {}),
          active: [...activeSkills],
        },
      };
      if (analysisContext.context_version) lastContextVersion = analysisContext.context_version;
      outcome = { ...outcome, result: analysisContext };
    }
    if (name === "list_skills" && !outcome.isError) {
      outcome = { ...outcome, result: { ...outcome.result, active_skills: [...activeSkills] } };
    }
    if (name === "get_workbench" && !outcome.isError) {
      const currentWorkbenchUrl = resolveWorkbenchUrl();
      if (currentWorkbenchUrl) {
        outcome.result.url = currentWorkbenchUrl;
        outcome.result.base_url = currentWorkbenchUrl;
      }
    }
    if (name === "optimize_scheduler" && !outcome.isError && workbenchUrl) {
      outcome.result.view = new URL(outcome.result.view, workbenchUrl).href;
    }
    if (trackedContextTools.has(name) && !outcome.isError) {
      outcome = attachAnalysisContext(outcome, await readAnalysisContext());
    }
    return toCallResult(outcome);
  });
  return server;
}
