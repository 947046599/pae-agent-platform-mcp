# PAE Agent Platform + MCP

本仓库将原 PAE 前后端平台与云端 MCP 服务放在同一个 monorepo 中，两边保留独立运行入口和完整 Git 历史。

## 仓库结构

| 目录 | 职责 |
|------|------|
| `frontend/` | 原平台页面、浏览器计算引擎、分析助手与技能 |
| `backend/` | 原平台 Python 后端、代理与会话服务 |
| `mcp/` | 云端 MCP 网关、本地数据桥、工作台与独立运行包 |
| `docker/` | 原平台容器部署配置 |
| `docs/` | 原平台架构与开发文档 |
| `skills/` | 原平台静态技能目录 |
| `test/` | 原平台自动化测试 |

## 运行入口

- 原平台页面与 FastAPI/Gradio 服务：使用根目录的 `backend/`、`frontend/` 和 `docker/`，说明见本文后续章节。
- 云端 MCP 与本地数据桥：使用 `mcp/`，部署与用户配置见 [`mcp/README.md`](mcp/README.md)。
- MCP 网关与本地桥保持独立 Node.js 包，方便单独部署到服务器；原平台页面继续使用根目录的前端与后端源码。

## 原平台

以下为原 AI 可视化负载分析平台的使用与开发说明。

平台只保留四项能力：

- **AI负载分析**：浏览器本地解析昇腾 Profiling 目录（不上传 CSV）
- **显存计算**：同源本地 KV Cache 计算器（模型 config 离线内置）
- **调度仿真**：本地 vllm-ascend 请求调度 what-if（当前数据组挂载 aisbench 分布图 / 服务化日志 / 实测结果）
- **Host分析**：工作台本机精确选文件导入 Host CPU trace（ftrace / perf script / tracing JSON / 已解析 xlsx），在浏览器里解析线程调度，不上传

前端用 Gradio 托管，页面仍是现有三列壳：左侧栏、中间主区（hash 切换）、右侧分析助手常驻。助手由 `@openai/agents` 构建（`agent.bundle.js`）。

后端藏住 `OPENAI_API_KEY`，把对话转发给 OpenAI 兼容网关，并落盘整站访问量与意见反馈。Skill 目录和解析都在前端。工作台标题旁小字为累计 / 本月 / 今日访客（按浏览器会话去重，同会话刷新不加；已有计数并入当前数据里的一个月，之后按自然月留在访问量文件中）。运维可通过前端同源地址查看：`GET http://<IP>:3000/api/v1/stats`、意见列表 `GET http://<IP>:3000/api/v1/feedback`（JSON 分别为 `/api/v1/stats/summary`、`/api/v1/feedback/summary`）。分析助手没有对应 tool，人设上也不应读取这些运维数据。

## 启动

用 Docker 起一个容器。页面在宿主机 `3000`，对话代理只监听容器内的 `127.0.0.1:8000`。项目根目录执行：

```bash
docker build -t swr.cn-south-1.myhuaweicloud.com/atomgit-ai/ascend-visualization:v1.0 -f docker/Dockerfile .
docker rm -f pae
docker run -d --name pae --restart unless-stopped \
  -p 3000:3000 \
  --env-file .env \
  -e API_BASE_URL=http://127.0.0.1:8000 \
  -e GRADIO_SERVER_NAME=0.0.0.0 \
  -e GRADIO_SERVER_PORT=3000 \
  -v /opt/atomgit:/opt/atomgit \
  -v "$PWD/frontend:/app/frontend" \
  -v "$PWD/skills:/app/skills" \
  swr.cn-south-1.myhuaweicloud.com/atomgit-ai/ascend-visualization:v1.0
```

`.env` 里配置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL`。未配置时页面可以看图。

- 界面：`http://<服务器IP>:3000`
- 页面健康检查：`http://<服务器IP>:3000/health`
- 对话代理健康检查：`http://<服务器IP>:3000/api/v1/health`
- 访问量展示：`http://<服务器IP>:3000/api/v1/stats`
- 访问量 JSON：`http://<服务器IP>:3000/api/v1/stats/summary`
- 意见收集展示：`http://<服务器IP>:3000/api/v1/feedback`
- 意见收集 JSON：`http://<服务器IP>:3000/api/v1/feedback/summary`

本机 3000 已被占用时，把 `-p 3000:3000` 改成 `-p 13000:3000`，并加上 `-e CORS_ORIGINS=http://localhost:13000,http://127.0.0.1:13000`。界面改为 `http://127.0.0.1:13000`。

`./frontend` 会挂进容器。目录里没有 `frontend/agent/dist/agent.bundle.js` 时，镜像启动时用构建好的包补上。

Docker Hub 拉基础镜像失败（`registry-1.docker.io` 返回 EOF）时，先从镜像站拉取并打成 Dockerfile 里的名字，再执行上面的 `docker build`：

```powershell
docker pull docker.m.daocloud.io/library/node:22-bookworm-slim
docker tag docker.m.daocloud.io/library/node:22-bookworm-slim node:22-bookworm-slim
docker pull docker.m.daocloud.io/library/python:3.12-slim
docker tag docker.m.daocloud.io/library/python:3.12-slim python:3.12-slim
```

构建时 BuildKit 仍会按 Dockerfile 里的 `node:22-bookworm-slim`、`python:3.12-slim` 访问 Docker Hub。这次请求若再失败，本地 tag 不会被用上，需要等 Hub 恢复后再构建。

## 使用

1. 工作台先**新建数据组**，再在组内挂载本机 Profiling 目录以及调度三源（服务化日志 / aisbench 请求分布图 / 实测结果）。同一时间只有一组生效；组内多源视为相关联。或侧栏切换 **AI负载分析** / **显存计算** / **调度仿真** / **Host分析**。操作顺序和案例见侧栏 **使用说明和案例**
2. 负载分析页（嵌在平台里）只看已挂载数据；单独打开 `index.html` 时仍可在页内导入。用 `http://IP` 打开时没有目录授权 API（只在 HTTPS / localhost 提供），会改用系统文件夹选择器；生产建议 HTTPS
3. 显存计算：同源本地计算器。当前数据组挂载 Profiling（Flash / Pro）后会预填模型与 DP/TP。切到无 Profiling 的组时不会沿用上一组预填。不访问外网
4. 调度仿真：三源在当前数据组内挂载（分布图是仿真负载，日志填服务化基准，实测锚定 TTFT/TPOT/ISL/OSL，不必一次挂齐）。平台内调度页不导入；单独打开 `index.html` 时仍可在页内导入前三源。调节 `max-num-batched-tokens` / `max-num-seqs` 看 TTFT、TPOT。仿真留在浏览器
5. 右侧助手跨页面常驻。Skill 按需激活：问热算子先 `activate_skill("profiling-query")`；问显存则 `activate_skill("kv-calculator")` 再用 `estimate_memory`（不要手编 GiB）；问调度则 `activate_skill("vllm-scheduler")` 再用 `simulate_scheduler`；问 Host 线程 / ftrace 则 `activate_skill("host-analysis")` 再用 `get_host_context`
6. Host分析：在工作台数据组添加「Host CPU 文件」，精确选择 `cpu_trace_all` / ftrace / xlsx 等单个文件（不同于 Profiling 选目录）。时长数字只能来自解析结果

对话需要 backend 配置：`OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL`。未配置时页面仍可本地看图。模型只收到聚合查询结果，不会上传 CSV。

## Skill（静态，`/skills/`）

启动只注入名称与描述；匹配后再读 `SKILL.md`，工具随激活出现。整体逻辑见 **[docs/architecture.md](docs/architecture.md)**；新增 Skill、工具或页面见 **[docs/extending.md](docs/extending.md)**。

| Skill | 能力 |
|-------|------|
| `profiling-query` | 浏览器本地：热算子 / 模块 / chunk 对比 |
| `kv-calculator` | 同源页 + `estimate_memory` 返回每 rank 预算链 GiB |
| `vllm-scheduler` | 同源页 + `simulate_scheduler` 返回 TTFT / TPOT / E2EL |
| `host-analysis` | Host 分析页 + `get_host_context` 返回已解析的线程 Top N 与打断指标 |
| `usage-guide` | 使用说明和案例里的场景；不返回测量数字 |

## 文档与目录

- 架构：`docs/architecture.md`（三项能力都在浏览器本地算，助手只调白名单 tool）
- 扩展开发：`docs/extending.md`（新增 Skill / 工具 / 页面）
- Cursor Skills：`skills/profiling-query/`、`skills/kv-calculator/`、`skills/vllm-scheduler/`、`skills/catalog.json`
- 负载分析：`frontend/workload-analysis/`
- Host分析：`frontend/host-analysis/`（浏览器本地解析 `js/analyzer.js`；`tools/trace_analyzer.py` 仍供命令行）
- 分析助手：`frontend/agent/` → `npm run build` → `dist/agent.bundle.js`
- 显存页：`frontend/kv-calculator/`（挂到 `/kv-calculator/`）
- 调度仿真：`frontend/vllm-scheduler/`（挂到 `/vllm-scheduler/`）
- 查询层：`frontend/query/`（总线、挂载、`profiling.js` / `kv_calculator.js` / `vllm_scheduler.js` 读数）
- 平台壳：`frontend/shell/`（由 `frontend/app.py` 的 Gradio Blocks 挂到 `/`）
- 测试：`test/`（`bash test/run.sh` 或见 `test/README.md`）
