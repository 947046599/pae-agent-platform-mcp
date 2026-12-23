# PAE 联机版 MCP

PAE 联机版 MCP 面向云端部署，由一台服务器服务多个用户，提供 Streamable HTTP 工具接口和浏览器工作台。本仓库是联机版的开发起点，代码自单机版（pae-mcp-standalone）最新版本复制而来；多用户隔离、按用户划分数据根等联机能力将在此仓库继续实现。

多用户部署可使用“云端网关 + 本地 Agent”模式：所有用户连接同一个 `/mcp` 地址，Agent 首次初始化时登记永久设备身份，之后执行需要文件的工具，用户数据始终留在各自电脑。该模式不需要登录页面或手工输入连接码，部署和配置见 [云端网关与本地 Agent](docs/agent-gateway.md)。

最终用户的一次配置流程见 [PAE MCP 用户使用说明](docs/user-guide.md)。

## 本机启动

需要 Node.js 22 或更新版本。在仓库根目录执行以下 PowerShell 命令。

```powershell
npm ci
New-Item -ItemType Directory -Force ./data | Out-Null
$env:PAE_MCP_DATA_ROOT = (Resolve-Path ./data).Path
$env:PAE_MCP_HTTP_AUTH = 'none'
npm start
```

打开 [MCP 工作台](http://127.0.0.1:8787/workbench) 管理数据组。客户端连接 `http://127.0.0.1:8787/mcp`，健康检查地址为 `http://127.0.0.1:8787/healthz`。免鉴权模式只允许监听环回地址。需要 Bearer 鉴权、容器部署或客户端配置时，见 [远程接入](docs/remote.md)。

## 工作台与工具

- **AI 负载分析**支持 Profiling ZIP、采集目录和 CSV，提供多卡、模型分层、算子明细和 Host API 分析。
- **显存计算**估算权重、KV Cache 池和并发，并可从 Profiling、服务化日志和组配置预填参数。
- **调度仿真**使用 aisbench 请求分布 HTML，可结合混部或 P/D 日志以及实测结果，比较调度参数、TTFT、TPOT 和请求时间线。
- **Host 分析**支持 ftrace、perf script、Chrome Trace、CSV 和 XLSX。带调度事件的 trace 可展示线程视图、CPU 时间线及统计。
- **模型结构分析**提供内置模型的结构图和前向算子路径。
- **社区日报**由 MCP 直接读取公开上游并缓存，可查询近期 PR；不占用数据组，也不依赖网页或平台后端。
- **使用说明和案例**内置流程、截图和常见输入示例，无需配置数据根。

MCP 客户端可通过 `tools/list` 获取完整工具和参数定义。主要入口见 [能力清单](docs/capability-map.md)。

## 数据目录

`PAE_MCP_DATA_ROOT` 指向服务进程可访问的数据目录。工作台建组或挂载时会写入该目录。也可以在目录下手动放置数据组，例如 `data/demo/pae-group.json`。

```json
{
  "name": "演示数据组",
  "profiling": { "path": "profiling", "name": "Profiling 目录" },
  "serviceLog": {
    "log": { "path": "logs/vllm.log", "name": "混部日志" },
    "plot": { "path": "scheduler/plot.html", "name": "请求分布" }
  },
  "host": { "path": "host/trace.ftrace", "name": "Host trace" }
}
```

按实际文件填写字段。路径相对于数据组目录。P/D 日志使用 `serviceLog.logP` 和 `serviceLog.logD`，请求分布使用 `plot`，实测结果使用 `stats`。也可以用以下命令从已有文件建组。

```powershell
node scripts/prepare-group.mjs --root ./data --group demo --host ./trace.ftrace
```

## 可选外部接入

`PAE_MCP_WEB_URL` 仅用于与已有 PAE 网页配对、同步上下文或定位。默认空值时，MCP 工作台和本地分析直接使用本服务的数据与内置资源。

社区日报默认直接读取公开上游，依次尝试 GitHub Raw、Fastly jsDelivr 和 Gcore jsDelivr。服务在内存中缓存 10 分钟，`refresh_community_daily` 最快每 30 秒重新读取一次；上游失败时继续使用最近一次成功数据。需要镜像时可单独设置 `PAE_MCP_COMMUNITY_STATE_URL`，不会复用网页或平台后端的地址配置。

## 测试

```sh
npm ci
npm test
npm run lint
```

测试默认使用仓库内的合成 ftrace 和运行时生成的数据。依赖真实采集材料的回归会在相应文件缺失时跳过。需要运行这些回归时，可以把授权样本放在本地的 `test/fixtures/`，或把 `PAE_MCP_TEST_FIXTURES_DIR` 指向样本目录。测试预期的文件名见 [样本路径定义](test/fixtures.mjs) 和 [样本可用性检查](test/fixture-options.mjs)。
