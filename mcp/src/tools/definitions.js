const GROUP = {
  type: "string",
  description: "数据组名称（数据根下的组目录名）；不传则用启动时 PAE_MCP_GROUP 指定的默认组",
  minLength: 1,
  maxLength: 64,
  pattern: "^[A-Za-z0-9][A-Za-z0-9._-]*$",
};
const CARD = { type: "string", minLength: 1, maxLength: 128, description: "卡：label、rank 号或 key；不传则用默认卡" };
const CARD_LIST = {
  type: "array", maxItems: 32, items: { type: "string", minLength: 1, maxLength: 128 },
};
const TOP50 = { type: "integer", minimum: 1, maximum: 50 };
const TOP20 = { type: "integer", minimum: 1, maximum: 20 };

function object(properties, required) {
  return { type: "object", additionalProperties: false, properties, ...(required ? { required } : {}) };
}

function profilingTool(name, description, properties = {}, required = []) {
  return { name, description, inputSchema: object({ group: GROUP, ...properties }, required) };
}

const tools = [];
const register = (tool) => tools.push(tool);

register({
  name: "get_analysis_context",
  description: "读取当前设备的统一分析上下文：工作台页面、数据组与挂载摘要、当前页面参数和结果、上下文版本、Skill 目录与推荐 Skill。领域工具会自动使用当前上下文；用户明确询问当前页面状态时可调用本工具刷新。",
  inputSchema: object({}),
});
register({
  name: "get_workbench",
  description: "打开独立工作台，返回当前组及各组挂载文件，以及用户电脑上的本地数据桥工作台链接。本工具只用于获取或打开工作台入口；查看平台当前界面时调用 get_workbench_context，不要操作浏览器。所有用户使用相同云端 MCP 地址，本地工作台位于各自的 127.0.0.1，不需要登录或填写访问令牌。",
  inputSchema: object({}),
});
register({
  name: "get_workbench_context",
  description: "读取独立 MCP 工作台当前界面、所在页面、数据组、实时参数、选择和结果。凡询问本平台、工作台或分析页面的当前界面、所在页面、页面状态或界面内容，先调用本工具；禁止使用浏览器、Computer Use 或桌面自动化读取平台页面。多标签页时读取最近使用的可见工作台，也可传 tab_id。无需浏览器控制或原平台配对。",
  inputSchema: object({ tab_id: { type: "string", pattern: "^[a-f0-9]{32}$" } }),
});
register({
  name: "manage_workbench",
  description: "管理独立工作台。create 新建并选中，select 切换，rename 改显示名，archive 归档，restore 恢复，mount 挂载组内相对路径，reference 引用授权根目录内已有 Profiling 路径且不复制文件，unmount 解除挂载。保留源文件。",
  inputSchema: object({
    action: { type: "string", enum: ["create", "select", "rename", "archive", "restore", "mount", "reference", "unmount"] },
    group: GROUP,
    name: { type: "string", minLength: 1, maxLength: 80 },
    slot: { type: "string", enum: ["profiling", "log", "logP", "logD", "plot", "stats", "host"] },
    path: { type: "string", minLength: 1, maxLength: 1024 },
    root_id: { type: "string", minLength: 16, maxLength: 16, pattern: "^[a-f0-9]{16}$" },
  }, ["action", "group"]),
});

register({
  name: "list_data_groups",
  description: "列出本地数据根下可用的具名数据组及各自已挂载的 Profiling / 服务日志 / Host。数据组分析工具可用 group 参数选择数据组。",
  inputSchema: object({}),
});

register({
  name: "get_model_structure",
  description: "查看指定模型的网络结构、层分组和前向算子路径，返回与平台模型结构分析页相同的独立交互 HTML。无需启动平台、配置数据根或配对。返回 text/html 资源链接，可经 resources/read 读取独立 HTML。",
  inputSchema: object({
    model: { type: "string", minLength: 1, maxLength: 128, description: "模型名或 ID，例如 GLM-5.3、DeepSeek-V4-Flash、Qwen3.8-27B" },
    version: { type: "string", minLength: 1, maxLength: 48, description: "算子图版本，例如 0.30；省略时使用该模型的默认版本" },
  }, ["model"]),
});

const profiling = [
  profilingTool("get_overview", "当前 Profiling 数据集概览：模型、数据集、卡、默认卡、阶段与总耗时。数据来自本地数据根中该组的 Profiling 原始目录或 Rank CSV。"),
  profilingTool("get_module_breakdown", "模块耗时拆分，可传 chunkK 指定 chunk、card 指定卡。", {
    chunkK: { type: "integer", minimum: 1 },
    card: CARD,
  }),
  profilingTool("get_hot_ops", "耗时最高的算子。scope=current 看当前 chunk，scope=file 看整张卡；可传 card。", {
    topN: TOP50,
    scope: { type: "string", enum: ["current", "file"] },
    card: CARD,
  }),
  profilingTool("search_ops", "按算子名或 Input Shapes 子串搜索，可传 card、scope、topN。", {
    q: { type: "string", minLength: 1, maxLength: 512 },
    topN: TOP50,
    scope: { type: "string", enum: ["current", "file"] },
    card: CARD,
  }, ["q"]),
  profilingTool("compare_chunks", "比较两个 chunk 的模块耗时差，可传 card。", {
    a: { type: "integer", minimum: 1 },
    b: { type: "integer", minimum: 1 },
    card: CARD,
  }),
  profilingTool("list_cards", "列出 Profiling 中的卡：label、pp/tp/ep、是否代表卡、算子明细是否已解析。"),
  profilingTool("get_comm", "查看某张卡上的集合通信核（hcom/Hccl/allReduce/allGather/alltoall/reduceScatter）。", {
    card: CARD,
    topN: TOP50,
  }),
  profilingTool("compare_cards", "对比多张卡的总耗时、通信耗时与热算子；可传 a/b 或 cards（最多 8 张）。", {
    a: { type: "string", minLength: 1, maxLength: 128 },
    b: { type: "string", minLength: 1, maxLength: 128 },
    cards: { ...CARD_LIST, maxItems: 8 },
    topN: TOP20,
  }),
  profilingTool("compare_card_chunks", "按模型 chunk 跨卡比较快慢：每段谁慢、slowN/dragUs 及 kind（hostGap=Host/PyTorch 空隙、compute=设备核、wait=快卡等待通信）。问快慢卡优先使用。", {
    cards: CARD_LIST,
    phase: { type: "string", enum: ["prefill", "decode"] },
  }),
  profilingTool("get_op_instances", "某算子在各卡上的每次调用：完整名、shape、绝对 startUs 与 durUs；每卡最多 30 条。", {
    q: { type: "string", minLength: 1, maxLength: 512 },
    cards: { ...CARD_LIST, maxItems: 8 },
    t0: { type: "number" },
    t1: { type: "number" },
    limit: { type: "integer", minimum: 1, maximum: 30 },
  }, ["q"]),
  profilingTool("align_op", "按调用位置对比同名算子：各卡按开始时间排序后的第 i 次为同一位置；可传 cards、index、offset。", {
    q: { type: "string", minLength: 1, maxLength: 512 },
    cards: { ...CARD_LIST, maxItems: 8 },
    index: { type: "integer", minimum: 1 },
    offset: { type: "integer", minimum: 0 },
  }, ["q"]),
  profilingTool("get_host_apis", "某张卡 Host 侧 api_statistic.csv 中耗时最高的接口；可传 card、level（acl/node/communication）、topN。数字是 Host API 耗时，不是设备算子耗时。", {
    card: CARD,
    level: { type: "string", minLength: 1, maxLength: 64 },
    topN: TOP50,
  }),
  profilingTool("search_host_apis", "在某张卡的 api_statistic.csv 里按 API 名子串搜索。", {
    q: { type: "string", minLength: 1, maxLength: 512 },
    card: CARD,
    level: { type: "string", minLength: 1, maxLength: 64 },
    topN: TOP50,
  }, ["q"]),
  profilingTool("compare_host_apis", "对比多张卡的 Host 接口；传 q 比较该 API，不传则比较总耗时与前 5 个接口。cards 最多 8 张。", {
    q: { type: "string", minLength: 1, maxLength: 512 },
    cards: { ...CARD_LIST, maxItems: 8 },
    level: { type: "string", minLength: 1, maxLength: 64 },
    topN: TOP20,
  }),
];
for (const item of profiling) register(item);

register({
  name: "get_memory_context",
  description: "读取显存计算当前状态：独立工作台或配对网页的当前参数、result（gib / pool / concurrency）和来源。后台标签页快照也可读取，返回 status、age_ms；同一数据组会合并 Profiling / 服务日志预填和 memory 配置。并发回答使用 effective_total / effective_per_rank；旧字段 effective 只是 effective_total 的兼容别名。问当前显存并发或刚改参数后先调用；只有参数变化或没有现成结果时才用 estimate_memory 做 what-if。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "estimate_memory",
  description: "用本地 KV Cache 计算引擎做显存 what-if：估算每 rank 可用 KV 与预算链（GiB）。仅当参数变化或网页/数据组没有现成 result 时才调用；已有网页 result 时优先 get_memory_context.result，不要重复估算。并发字段以 effective_total / effective_per_rank 为准，旧字段 effective 只是 total 的兼容别名。可覆盖 model、quantization、device_type、num_npus、tp/dp/ep、input_len/output_len、chat_template、max_model_len、max_num_seqs、max_num_batched_tokens、gpu_memory_utilization、block_size、num_speculative_tokens、kv_cache_memory_gb、checkpoint_weight_gb_per_npu；无网页/日志时也能显式计算。数字只来自本工具返回。",
  inputSchema: object({
    group: GROUP,
    model: { type: "string", minLength: 1, maxLength: 128 },
    tp: { type: "integer", minimum: 1, maximum: 1024 },
    dp: { type: "integer", minimum: 1, maximum: 1024 },
    ep: { type: "integer", minimum: 0, maximum: 4096 },
    num_npus: { type: "integer", minimum: 1, maximum: 4096 },
    input_len: { type: "integer", minimum: 1, maximum: 10000000 },
    output_len: { type: "integer", minimum: 0, maximum: 10000000 },
    quantization: { type: "string", enum: ["bf16", "w8a8", "w4a8", "fp8", "fp4"] },
    device_type: { type: "string", minLength: 1, maxLength: 32, pattern: "^[A-Za-z0-9 _-]+$" },
    gpu_memory_utilization: { type: "number", minimum: 0.1, maximum: 0.99 },
    max_model_len: { type: "integer", minimum: 1, maximum: 10000000 },
    max_num_seqs: { type: "integer", minimum: 1, maximum: 100000 },
    max_num_batched_tokens: { type: "integer", minimum: 1, maximum: 10000000 },
    block_size: { type: "integer", minimum: 1, maximum: 65536 },
    num_speculative_tokens: { type: "integer", minimum: 0, maximum: 64 },
    chat_template: { type: "string", enum: ["none", "chat-thinking", "chat-no-thinking"] },
    kv_cache_memory_gb: { type: "number", minimum: 0, maximum: 1000000 },
    checkpoint_weight_gb_per_npu: { type: "number", minimum: 0, maximum: 1000000 },
    weight_full_gb: { type: "number", minimum: 0, maximum: 10000000 },
  }),
});

const calculatorFields = { ...tools.find(tool => tool.name === "estimate_memory").inputSchema.properties };
delete calculatorFields.group;
register({
  name: "get_memory_calculator",
  description: "独立推理显存建模。估算每 rank 的 KV Cache、Token 池与并发，返回可离线调参的 HTML，使用 resources/read 展示。950DT 96G 传 device_type=950DT、hbm_gib=96。无需配对，回答中说明模型默认部署参数。",
  inputSchema: object({
    ...calculatorFields,
    weight_repo: { type: "string", minLength: 1, maxLength: 200, description: "模型目录中的权重仓库 owner/repo" },
    aclgraph_count: { type: "integer", minimum: 0, maximum: 100000 },
    cann_gb: { type: "number", minimum: 0, maximum: 4096 },
    kv_cache_dtype: { type: "string", enum: ["auto", "bf16", "fp8"] },
    enable_dsa_cp: { type: "boolean" },
    device_type: { type: "string", enum: ["A2", "A3", "950PR", "950DT"] },
    hbm_gib: { type: "number", minimum: 1, maximum: 4096, description: "每 rank 名义显存 GiB，含系统预留" },
  }, ["model", "device_type"]),
});

register({
  name: "get_servicelog_context",
  description: "读取该组服务化启动日志映射后的 KV 预填参数（模型/DP/TP/PP/EP、mml/mns/mnbt、KV 锚点等），区分未挂载与解析不到。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "get_usage_guide",
  description: "打开 MCP 工作台的使用说明和案例。介绍数据组与各分析工具的操作、图文示例和常用提问。通过 resources/read 读取可离线使用的 HTML。",
  inputSchema: object({}),
});

register({
  name: "get_workload_analyzer",
  description: "打开独立 AI 负载分析页，预填数据组的昇腾 Profiling。可离线查看模型分层、模块耗时、卡与 chunk、算子时间线及明细表，支持本地导入和结果导出。通过 resources/read 读取 text/html 资源。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "get_scheduler_simulator",
  description: "打开独立 vLLM-Ascend 调度仿真，优先预填当前数据组的请求分布图、服务化日志和实测结果。可在页面离线导入数据、调参、看请求时间线与并发图、对比基线。通过 resources/read 读取 text/html 资源。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "get_scheduler_context",
  description: "读取独立工作台调度页的当前参数和结果，包括后台标签页的最近快照并返回 status、age_ms；也可读取指定组的仿真基线。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "simulate_scheduler",
  description: "用本地调度引擎做 what-if 仿真：可覆盖 mnbt/max_num_batched_tokens、mns/max_num_seqs、max_model_len、kvTokens、mode、rate、clientC/max_concurrency、policy；返回 TTFT/TPOT 等指标与 precision。失败时返回 error，不要编造时延。",
  inputSchema: object({
    group: GROUP,
    mnbt: { type: "integer", minimum: 16, maximum: 10000000 },
    max_num_batched_tokens: { type: "integer", minimum: 16, maximum: 10000000 },
    mns: { type: "integer", minimum: 1, maximum: 100000 },
    max_num_seqs: { type: "integer", minimum: 1, maximum: 100000 },
    max_model_len: { type: "integer", minimum: 64, maximum: 10000000 },
    kvTokens: { type: "integer", minimum: 1024, maximum: 1000000000000 },
    mode: { type: "string", enum: ["closed", "open", "rate"] },
    rate: { type: "number", minimum: 0.01, maximum: 1000000 },
    clientC: { type: "integer", minimum: 1, maximum: 100000 },
    max_concurrency: { type: "integer", minimum: 1, maximum: 100000 },
    policy: { type: "string", enum: ["fcfs", "srf"] },
  }),
});

register({
  name: "optimize_scheduler",
  description: "一次完成独立 MCP 工作台的 TPOT 或 TTFT 调优。固定当前组的请求负载和 KV 容量，比较批宽、批 token 预算和策略，返回基线、最佳结果、TTFT 与吞吐。用户要求调整参数时传 apply:true，直接应用到本组调度仿真页；只比较时省略 apply。无需网页配对。",
  inputSchema: object({
    group: GROUP,
    objective: { type: "string", enum: ["tpot", "ttft"], description: "优先降低的平均时延，默认 tpot" },
    apply: { type: "boolean", description: "将改进方案应用到独立调度仿真页" },
    min_throughput_ratio: { type: "number", minimum: 0, maximum: 1, description: "保留基线吞吐的最低比例，可选" },
    max_ttft_ratio: { type: "number", minimum: 1, maximum: 1000, description: "允许的平均 TTFT 相对基线的最大倍数，可选" },
  }),
});

register({
  name: "get_host_analyzer",
  description: "打开独立 Host 分析页，预填数据组挂载的 Host trace 或统计表。支持线程与 CPU 筛选、CPU 调度时间线、PID 明细与统计图。通过 resources/read 读取 text/html 资源。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "get_host_context",
  description: "读取 Host CPU trace 当前解析结果，后台标签页快照也可读取并返回 status、age_ms。包含文件、格式、summary、Top 线程列表（运行/被抢占/资源受限/中断/切换/迁移等），时长单位微秒；支持 ftrace、perf script、Chrome tracing JSON、已解析 csv/xlsx 及 gz/zip 封装。",
  inputSchema: object({ group: GROUP }),
});

register({
  name: "search_community_prs",
  description: "按模型或特性读取 vLLM-Ascend 社区日报最近的 PR。MCP 直接读取社区日报公开上游，不依赖数据组、本地文件、网页或平台后端；自动缓存 10 分钟，上游失败时回退最近一次成功数据。可传 model、feature、category（bugfix/feature/performance/other，也接受中文 修复/功能/性能/其他）、days（1-30）、limit（1-20）。",
  inputSchema: object({
    model: { type: "string", minLength: 1, maxLength: 128 },
    feature: { type: "string", minLength: 1, maxLength: 128 },
    category: { type: "string", minLength: 1, maxLength: 32 },
    days: { type: "integer", minimum: 1, maximum: 30 },
    limit: { type: "integer", minimum: 1, maximum: 20 },
  }),
});

register({
  name: "refresh_community_daily",
  description: "立即尝试重新读取社区日报公开上游，并返回数据生成时间、模型数量和缓存状态。与缓存查询共用更新策略：30 秒内重复刷新复用缓存，正常查询自动缓存 10 分钟；上游失败时继续返回最近一次成功数据。不依赖数据组、网页或平台后端。",
  inputSchema: object({}),
});

register({
  name: "list_skills",
  description: "Discovery：列出 Skill 的 id、名称、描述、状态、声明工具和当前 MCP 会话已激活列表。需要正文时用 activate_skill。web-fetch 的能力由宿主的联网工具提供，本服务器不实现抓取。",
  inputSchema: object({}),
});

register({
  name: "activate_skill",
  description: "Activation：激活当前 MCP 会话中的 Skill，读取 SKILL.md 正文、声明工具，并自动返回当前设备的 analysis_context（页面、数据组、参数、结果摘要、上下文版本）。领域工具在对应 Skill 激活前会被服务端拒绝。",
  inputSchema: object({
    id: { type: "string", minLength: 1, maxLength: 128, pattern: "^[a-z0-9][a-z0-9-]*$" },
  }, ["id"]),
});

register({
  name: "read_skill_file",
  description: "读取已激活 Skill 的 references/ 补充材料（相对路径必须以 references/ 开头）；对应 Skill 尚未激活时返回 skill_not_activated。",
  inputSchema: object({
    id: { type: "string", minLength: 1, maxLength: 128, pattern: "^[a-z0-9][a-z0-9-]*$" },
    path: { type: "string", minLength: 1, maxLength: 256, pattern: "^references/[A-Za-z0-9._/-]+$" },
  }, ["id", "path"]),
});

register({
  name: "skill_detect",
  description: "识别某个 Skill 对应的已挂载本地数据与可调用工具：返回 skill 信息、该组内已挂载的数据域、可用工具清单和领域说明（不再返回浏览器页面地址）。",
  inputSchema: object({
    skill_id: { type: "string", minLength: 1, maxLength: 128, pattern: "^[a-z0-9][a-z0-9-]*$" },
    group: GROUP,
  }, ["skill_id"]),
});

const WEB_CARD = {
  type: "object",
  additionalProperties: false,
  properties: {
    index: { type: "integer", minimum: 0 },
    key: { type: "string", minLength: 1, maxLength: 128 },
    label: { type: "string", minLength: 1, maxLength: 128 },
    rank: {
      type: "object",
      additionalProperties: false,
      properties: {
        dp: { type: "integer", minimum: 0 },
        pp: { type: "integer", minimum: 0 },
        tp: { type: "integer", minimum: 0 },
        dcp: { type: "integer", minimum: 0 },
        ep: { type: "integer", minimum: 0 },
        rn: { type: "integer", minimum: 0 },
      },
    },
  },
};

const WEB_GROUP_ID = { type: "string", minLength: 1, maxLength: 128 };

register({
  name: "pair_web_session",
  description: "用网页联动面板显示的配对码，把本 MCP 会话与当前浏览器标签页配对。配对码需手动传入，令牌只保存在当前会话内；未配置网页服务时不要调用。",
  inputSchema: object({
    code: { type: "string", minLength: 4, maxLength: 64 },
    agent_name: { type: "string", minLength: 1, maxLength: 64, pattern: "^[A-Za-z0-9._-]+$" },
  }),
});

register({
  name: "get_web_context",
  description: "读取已配对原平台网页会话的当前界面、所在页面（page / page_state 摘要）、当前数据组、卡与选择（版本），以及本机数据组绑定关系。凡询问已配对 PAE 平台的当前界面、页面状态、当前页在做什么或刚改了什么参数，优先调用本工具；禁止使用浏览器、Computer Use 或桌面自动化读取平台页面。未配置/未配对/断线时返回可操作提示；回包不含令牌与原始数据。",
  inputSchema: object({}),
});

register({
  name: "get_workbench_mounts",
  description: "读取网页工作台实际显示的挂载清单：每个数据组的 id/名称、挂载源类型（profiling/log/logP/logD/plot/stats/host）、显示文件名，以及该组的本地登记状态（mcp.status / registered / local_group / error）。即使 PAE_MCP_DATA_ROOT 未配置或该组未登记，只要网页仍持有挂载信息即可返回清单；原始文件与本机路径不上报。",
  inputSchema: object({}),
});

register({
  name: "bind_web_group",
  description: "把网页当前数据组（或显式 web_group_id）绑定到本机数据根下的具名数据组，绑定关系保存在网页联动服务中；同名不会自动关联，必须显式绑定。绑定后分析工具在参数省略时可使用网页当前组与选择。",
  inputSchema: object({
    group: GROUP,
    web_group_id: WEB_GROUP_ID,
  }, ["group"]),
});

register({
  name: "locate_web",
  description: "让已配对的网页把当前图表定位到指定卡、pass/chunk、层或算子，等待网页应用后的回执。target 字段支持 kind、passIdx、chunkK、layer/w0/w1、op 等；默认按网页当前选择版本校验，过期或目标不存在会明确返回。",
  inputSchema: object({
    kind: { type: "string", enum: ["file", "pass", "layer", "chunk", "op"] },
    passIdx: { type: "integer", minimum: 0 },
    chunkK: { type: "integer", minimum: 1 },
    chunk: { type: "integer", minimum: 1 },
    layerJ: { type: "integer", minimum: 0 },
    layer: { type: "integer", minimum: 0 },
    w0: { type: "integer", minimum: 0 },
    w1: { type: "integer", minimum: 0 },
    t0: { type: "number" },
    t1: { type: "number" },
    phase: { type: "string", minLength: 1, maxLength: 64 },
    st: { type: "integer", minimum: 0 },
    op: { type: "string", minLength: 1, maxLength: 512 },
    card: WEB_CARD,
    dataset_id: { type: "string", minLength: 1, maxLength: 128 },
    expected_version: { type: "integer", minimum: 0 },
    wait_ms: { type: "integer", minimum: 50, maximum: 15000 },
  }, ["kind"]),
});

const APPLY_GROUP = { type: "string", minLength: 1, maxLength: 128, description: "预期网页数据组 id；不传则用网页当前组。页面或组切换后服务端会拒绝把旧请求应用到新目标" };
const APPLY_VERSION = { type: "integer", minimum: 0, description: "预期选择版本；不传则用网页当前版本，变化后返回 stale_selection" };
const APPLY_WAIT = { type: "integer", minimum: 50, maximum: 15000, description: "等待网页回执的毫秒数" };

register({
  name: "apply_scheduler_params",
  description: "把调度参数应用到网页调度仿真页：写入准确值（不被滑块步长舍入）、触发网页重新仿真，并返回回执（实际应用参数、完成请求数 done、抢占数 preempts、带单位 s 的 TTFT/TPOT 均值与尾延迟 p50/p90/p99）。预试算用 simulate_scheduler（不碰表单）；本工具是正式应用：未配置网页联动时直接写入独立工作台（/workbench）当前标签页的调度仿真页，无需配对码；配置了网页联动时写入已配对的平台页面。两者都要求页面当前在调度仿真页且数据组未切换。可覆盖 mnbt、mns、mml、kv_tokens、block_size、chunked、long_th、policy、srf_th、long_max_wait_ms、prefix_cache、prefix_hit、mode、rate、client_c、req_num、pd_mode、p_parallel、d_parallel。",
  inputSchema: object({
    mnbt: { type: "integer", minimum: 16, maximum: 10000000 },
    mns: { type: "integer", minimum: 1, maximum: 100000 },
    mml: { type: "integer", minimum: 64, maximum: 10000000 },
    kv_tokens: { type: "integer", minimum: 1024, maximum: 1000000000000 },
    block_size: { type: "integer", minimum: 1, maximum: 65536 },
    chunked: { type: "boolean" },
    long_th: { type: "integer", minimum: 0, maximum: 10000000 },
    max_pp: { type: "integer", minimum: 1, maximum: 1024 },
    policy: { type: "string", enum: ["fcfs", "srf"] },
    srf_th: { type: "integer", minimum: 1, maximum: 10000000 },
    long_max_wait_ms: { type: "number", minimum: 0, maximum: 3600000 },
    prefix_cache: { type: "boolean" },
    prefix_hit: { type: "number", minimum: 0, maximum: 1 },
    mode: { type: "string", enum: ["closed", "open", "rate"] },
    rate: { type: "number", minimum: 0.01, maximum: 1000000 },
    client_c: { type: "integer", minimum: 1, maximum: 100000 },
    req_num: { type: "integer", minimum: 0, maximum: 1000000000 },
    pd_mode: { type: "string", enum: ["colocated", "disagg"] },
    p_parallel: { type: "object", additionalProperties: false, properties: { dp: { type: "integer", minimum: 1 }, tp: { type: "integer", minimum: 1 }, pp: { type: "integer", minimum: 1 }, ep: { type: "integer", minimum: 1 } } },
    d_parallel: { type: "object", additionalProperties: false, properties: { dp: { type: "integer", minimum: 1 }, tp: { type: "integer", minimum: 1 }, pp: { type: "integer", minimum: 1 }, ep: { type: "integer", minimum: 1 } } },
    expected_group_id: APPLY_GROUP,
    expected_version: APPLY_VERSION,
    wait_ms: APPLY_WAIT,
  }),
});

register({
  name: "apply_memory_params",
  description: "把显存参数应用到网页显存计算页：写入准确值、触发页面重算，并返回回执（页面 result：gib / pool / concurrency）。预试算用 estimate_memory（不碰表单）；本工具是正式应用：未配置网页联动时直接写入独立工作台（/workbench）当前标签页的显存计算页，无需配对码；配置了网页联动时写入已配对的平台页面。两者都要求页面当前在显存计算页且数据组未切换。可覆盖 model、quantization、device_type、num_npus、tp、input_len、output_len。",
  inputSchema: object({
    model: { type: "string", minLength: 1, maxLength: 128 },
    quantization: { type: "string", enum: ["bf16", "w8a8", "w4a8", "fp8", "fp4"] },
    device_type: { type: "string", minLength: 1, maxLength: 32, pattern: "^[A-Za-z0-9 _-]+$" },
    num_npus: { type: "integer", minimum: 1, maximum: 4096 },
    tp: { type: "integer", minimum: 1, maximum: 1024 },
    input_len: { type: "integer", minimum: 1, maximum: 10000000 },
    output_len: { type: "integer", minimum: 0, maximum: 10000000 },
    expected_group_id: APPLY_GROUP,
    expected_version: APPLY_VERSION,
    wait_ms: APPLY_WAIT,
  }),
});

export const TOOLS = tools;
