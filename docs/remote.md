# PAE MCP 远程接入（Streamable HTTP `/mcp`）

多用户共享服务器部署优先使用“云端网关 + 本地 Agent”的自动专属通道模式，见 [云端网关与本地 Agent](agent-gateway.md)。下文保留单数据根直连模式，适合可信组或本机访问。

PAE MCP 通过 Streamable HTTP 提供 `POST/GET/DELETE /mcp`，通过 `GET /healthz` 提供健康检查。

## 启动

```bash
# 在 MCP 包根目录执行
npm ci
export PAE_MCP_HTTP_TOKEN="$(openssl rand -hex 32)"   # 必需；无令牌拒绝启动
# 可选：export PAE_MCP_DATA_ROOT=/srv/pae-data
node bin/pae-mcp-http.js
```

默认只绑定 `127.0.0.1:8787`。容器内才显式绑定 `0.0.0.0`，并用宿主机 loopback 映射：

```bash
docker build -t pae-mcp-http .
docker run --rm -p 127.0.0.1:8787:8787 \
  -e PAE_MCP_HTTP_TOKEN="$PAE_MCP_HTTP_TOKEN" \
  -v /srv/pae-data:/srv/pae-data:ro \
  -e PAE_MCP_DATA_ROOT=/srv/pae-data \
  pae-mcp-http

# 长期运行（会话/配对在内存，容器重启后客户端自动重连并重新配对即可）
docker run -d --name pae-mcp-http --restart unless-stopped \
  -p 127.0.0.1:8787:8787 \
  -e PAE_MCP_HTTP_TOKEN="$PAE_MCP_HTTP_TOKEN" \
  -v /srv/pae-data:/srv/pae-data:ro \
  -e PAE_MCP_DATA_ROOT=/srv/pae-data \
  pae-mcp-http
```

以上容器示例以只读方式挂载数据根，适用于查询和分析。需要从工作台建组、挂载或移除数据源时，请给容器运行用户配置该目录的写入权限，并将挂载选项改为可写。

## 配置

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PAE_MCP_HTTP_HOST` | `127.0.0.1` | 监听地址；容器内设 `0.0.0.0`，宿主机仍只映射 loopback |
| `PAE_MCP_HTTP_PORT` | `8787` | 监听端口 |
| `PAE_MCP_HTTP_TOKEN` | 无 | Bearer 模式下必需；令牌，恒时比较，覆盖 `/mcp` 全部协议操作 |
| `PAE_MCP_HTTP_AUTH` | `bearer` | `bearer`（默认，必须配置 token）或 `none`（**仅限环回绑定**：本机开发免鉴权试用；`0.0.0.0` 等非环回地址直接拒绝启动） |
| `PAE_MCP_HTTP_ALLOWED_ORIGINS` | 空 | 逗号分隔的浏览器来源白名单；默认拒绝一切带 `Origin` 的跨域请求，不提供 CORS |
| `PAE_MCP_HTTP_MAX_SESSIONS` | `32` | 并发 MCP 会话上限（内存） |
| `PAE_MCP_HTTP_SESSION_IDLE_MS` | `1800000` | 会话闲置清理，默认 30 分钟 |
| `PAE_MCP_HTTP_BODY_LIMIT_BYTES` | `2097152` | 单请求体上限 |
| `PAE_MCP_DATA_ROOT` | 空 | 服务端本地数据根；只能是**服务端**目录，读不到调用者电脑上的文件 |
| `PAE_MCP_WEB_URL` | 空 | 可选，PAE 网页服务基址，用于网页联动 |

TLS 由反向代理终止；示例默认 HTTP 只监听 localhost，公网暴露前必须加反代与 TLS。

### 本机免鉴权（可选）

只在本机试用、不想每次带 Bearer 时，可以显式关闭鉴权（仍强制环回绑定）：

```bash
export PAE_MCP_HTTP_AUTH=none
node bin/pae-mcp-http.js          # 无需 PAE_MCP_HTTP_TOKEN
```

此时 `Authorization` 头可省略，但服务只接受来自 `127.0.0.1`/`localhost` 的客户端；
不要把 `PAE_MCP_HTTP_AUTH=none` 与 `PAE_MCP_HTTP_HOST=0.0.0.0` 或公网反代一起使用。
默认（不设置该变量）仍是强制 Bearer。

## 反向代理（Nginx 示例）

```nginx
server {
  listen 443 ssl;
  server_name pae.example.com;
  # ssl_certificate ...; ssl_certificate_key ...;

  location /mcp {
    proxy_pass http://127.0.0.1:8787;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_buffering off;        # SSE 必须无缓冲
    proxy_cache off;
    proxy_read_timeout 3600s;   # 长连接 / SSE
    proxy_send_timeout 3600s;
  }

  location = /healthz {
    proxy_pass http://127.0.0.1:8787/healthz;
  }
}
```

- 不需要 WebSocket；GET `/mcp` 的 SSE 流需要关闭代理缓冲并放宽读超时。
- 浏览器跨域默认拒绝，只做 Bearer 鉴权；确需浏览器直连时用
  `PAE_MCP_HTTP_ALLOWED_ORIGINS` 明确白名单，不自行实现 CORS `*`。

## 客户端示例（Bearer）

> 各客户端版本对远程 MCP 与自定义请求头的支持不同，请以官方文档与实测为准；下面是最小可用写法。

### Codex（`~/.codex/config.toml`）

```toml
[mcp_servers.pae]
url = "https://pae.example.com/mcp"
bearer_token_env_var = "PAE_MCP_HTTP_TOKEN"
```

### Claude Code

```bash
claude mcp add --transport http pae https://pae.example.com/mcp \
  --header "Authorization: Bearer $PAE_MCP_HTTP_TOKEN"
```

### Cursor（`~/.cursor/mcp.json` 或项目 `.cursor/mcp.json`）

```json
{
  "mcpServers": {
    "pae": {
      "url": "https://pae.example.com/mcp",
      "headers": { "Authorization": "Bearer ${env:PAE_MCP_HTTP_TOKEN}" }
    }
  }
}
```

### VS Code（项目 `.vscode/mcp.json`）

```json
{
  "inputs": [
    { "id": "pae-token", "type": "promptString", "description": "PAE MCP Bearer Token", "password": true }
  ],
  "servers": {
    "pae": {
      "type": "http",
      "url": "https://pae.example.com/mcp",
      "headers": { "Authorization": "Bearer ${input:pae-token}" }
    }
  }
}
```

## 协议与运维

- 真实 MCP 会话：`initialize` 返回 `Mcp-Session-Id`；后续请求、GET SSE 流与 DELETE 都带该头。
  每个 HTTP 会话有独立的网页联动配对上下文（AsyncLocalStorage），多客户端互不可见。
- 会话与配对：配对只存在进程内存（单副本）。**短暂网络断开**（客户端与服务端都未过期）
  可复用未过期会话与配对；只有**进程重启**或**闲置超过
  `PAE_MCP_HTTP_SESSION_IDLE_MS` 被清理**后才需要重新 `initialize` 并重新
  `pair_web_session`。高可用用健康探针 + 有限隔离，不引入网关/数据库；容器长期运行示例可加
  `--restart unless-stopped`，重启后由客户端自动重连重新配对。
- 健康检查：`GET /healthz` 返回 `{ ok, status, sessions, uptime_s, endpoint }`（只读存活信息）。
- 工作台自动登录：已鉴权的 MCP 调用 `get_workbench` 会返回带短期一次性票据的工作台链接。浏览器打开后票据自动换取 HttpOnly、SameSite=Strict 的工作台会话 Cookie，并立即从地址栏移除；Agent 不需要浏览器控制能力，用户也不需要再次填写访问令牌。
- HTTP 外层错误：顶层 `{ code(大写), message(中文), requestId }`（500 也带真实 requestId）；
  错误码登记见 [`mcp/error-codes.md`](../error-codes.md)。MCP 协议内部错误保持标准 JSON-RPC。
- 日志只结构化记录 `request_id` 与 `code`，不记录请求体与密钥；容器支持 `SIGTERM` / `SIGINT` 优雅停止。
- 网页联动同步选择和摘要。MCP 读取数据时使用服务端数据根，需要分析的原始文件应保存在服务端可访问的挂载目录。
- 共享 token 与数据根属于**同一个可信组**，不是多租户用户鉴权：同一 token 的客户端可访问同一数据根。

## 快速验证

```bash
TOKEN=...; URL=https://pae.example.com/mcp
curl -sS -X POST "$URL" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"curl","version":"1"}}}' \
  -D - | sed -n '1,20p'      # 记下响应头里的 mcp-session-id
```
