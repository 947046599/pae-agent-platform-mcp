# PAE MCP 能力清单

客户端可以通过 `tools/list` 查看参数。返回 HTML 资源的工具会在结果中提供 `artifact.uri`，可用 `resources/read` 获取页面。交互页面由用户电脑上的本地数据桥工作台提供，不在云端保存或运行用户数据。

| 能力 | MCP 工具 | 本地输入 |
| --- | --- | --- |
| 分析上下文 | `get_analysis_context` | 当前设备工作台页面、数据组和已激活 Skill |
| 工作台 | `get_workbench`、`list_data_groups` | 可选数据根，用于管理数据组 |
| AI 负载分析 | `get_workload_analyzer`、`get_overview`、`list_cards`、`get_hot_ops` 等 | Profiling 目录、CSV 或 ZIP |
| 显存计算 | `get_memory_calculator`、`get_memory_context`、`estimate_memory` | 显式计算参数，或数据组中的 Profiling、服务日志和显存配置 |
| 调度仿真 | `get_scheduler_simulator`、`get_scheduler_context`、`simulate_scheduler`、`optimize_scheduler` | aisbench 请求分布，服务化日志和实测结果可选 |
| Host 分析 | `get_host_analyzer`、`get_host_context` | ftrace、perf script、Chrome Trace、CSV 或 XLSX |
| 模型结构分析 | `get_model_structure` | 模型和版本 |
| 服务化日志 | `get_servicelog_context` | 混部日志，或 P 和 D 两份日志 |
| 社区日报 | `search_community_prs`、`refresh_community_daily` | 无；直接读取公开上游并自动缓存 |
| 使用说明和案例 | `get_usage_guide` | 内置页面及图片 |
| 技能 | `list_skills`、`activate_skill`、`read_skill_file`、`skill_detect` | 内置技能目录；按 MCP 会话激活后使用 |

## 当前工作台页面

云端 MCP 的 `get_workbench` 请求会转发到当前设备身份对应的本地数据桥，返回该电脑自己的 `http://127.0.0.1:<端口>/workbench`。本地工作台不需要登录或填写令牌，也不会由云端保存用户数据。

调用 `get_workbench_context` 可读取独立工作台的当前页面、当前数据组、表单参数和结果摘要。工具覆盖工作台首页、显存计算、调度仿真、AI 负载分析、Host 分析、模型结构和使用说明。打开工作台后会自动同步，客户端无需安装浏览器工具。

`live` 表示有可见页面的最新快照，`background` 表示有近期后台快照，`unavailable` 表示没有可用页面。多标签页时默认选最近使用的可见页面，也可传回包中的 `tab_id`。显存或调度重新计算时可能返回 `ready: false`，完成后会更新结果。显存金额为每 rank 的 GiB，调度时延为秒，Host 和 Profiling 时长为微秒。

领域工具需要先激活对应 Skill。`activate_skill` 会同时返回当前 `analysis_context`，其中包含页面、数据组、参数、结果摘要、上下文版本、Skill 目录和已激活 Skill。领域工具会自动使用当前页面和数据组默认参数，显式参数始终优先；响应中的 `analysis_context` 表示上下文版本变化，`context_meta` 表示版本未变化。需要主动刷新时调用 `get_analysis_context`。

快照通过本地工作台同源接口同步，由用户电脑上的数据桥仅保留最近状态和白名单摘要。关闭页面或心跳到期后不再返回该页面；原始文件和访问令牌不会写入快照。

## 选择数据组

用 `list_data_groups` 查看组及挂载情况。支持 `group` 的分析工具以显式参数为准。未指定时，可以在启动时用 `PAE_MCP_GROUP` 选择默认组。部分页面也提供直接导入文件的入口。

## 可选网页联动

配置 `PAE_MCP_WEB_URL` 后，可以用 `pair_web_session` 配对已有 PAE 网页，再调用 `get_web_context`、`get_workbench_mounts` 查询网页状态。需要联动选择本地数据组时用 `bind_web_group`。定位或把参数应用到网页时，调用 `locate_web`、`apply_scheduler_params` 或 `apply_memory_params`。工作台内置的交互页、`simulate_scheduler` 和 `estimate_memory` 直接在 MCP 服务中运行。

云端网关只保存当前 MCP 会话的配对状态。需要访问本地数据组的网页联动调用会连同服务地址和当前会话上下文转发给数据桥，数据桥只在本次调用内使用，不把配对令牌写入磁盘。
