# PAE MCP 错误码登记

HTTP 外层错误按团队约定**恰为顶层** `{ "code", "message", "requestId" }`：
`code` 大写英文、`message` 中文、`requestId` 本次请求编号（500 也带真实 requestId，不输出异常详情）。
MCP 协议内部错误保持标准 JSON-RPC（-32700 / -32600 / -32601 / -32602 / -32001 等），不在此表登记。
日志只结构化记录 `request_id` 与 `code`，不记录请求体与密钥。

| code（HTTP 外层） | HTTP 状态 | 说明 / 触发 |
|---|---|---|
| `UNAUTHORIZED` | 401 | 缺少或错误的 `Authorization: Bearer <token>`；默认 HTTP 模式强制 Bearer，无令牌拒绝启动。`PAE_MCP_HTTP_AUTH=none`（仅环回）时不校验该头 |
| `ORIGIN_NOT_ALLOWED` | 403 | 请求带 `Origin` 且不在 `PAE_MCP_HTTP_ALLOWED_ORIGINS` 白名单（默认全拒） |
| `ROUTE_NOT_FOUND` | 404 | 非 `/mcp`、非 `/healthz` 的路由 |
| `SESSION_NOT_FOUND` | 404 | `Mcp-Session-Id` 对应会话不存在/已过期；断线/重启后需重新 initialize 并重新配对 |
| `SESSION_REQUIRED` | 400 | 新会话未先发 `initialize`，或带会话请求缺少 `Mcp-Session-Id` 头 |
| `INVALID_JSON` | 400 | 请求体不是合法 JSON 或为空 |
| `PAYLOAD_TOO_LARGE` | 413 | 请求体超过 `PAE_MCP_HTTP_BODY_LIMIT_BYTES` |
| `REQUEST_ABORTED` | 400 | 请求体读取被中断 |
| `TOO_MANY_SESSIONS` | 429 | 会话数达到 `PAE_MCP_HTTP_MAX_SESSIONS` |
| `METHOD_NOT_ALLOWED` | 405 | `/mcp` 只支持 GET / POST / DELETE（含 OPTIONS 预检） |
| `UNSUPPORTED_MEDIA_TYPE` | 415 | POST 请求体不是 `application/json` |
| `INTERNAL` | 500 | 未预期内部错误 |

工具层错误（`errorResult` / `ToolError`）沿用现有小写 code 与中文 message，走工具回包
`isError`，不属 HTTP 外层错误。网页联动（`PAE_MCP_WEB_URL`）的 HTTP 错误码仍由
`frontend/web_link.py` 维护（`pair_code_invalid`、`unauthorized`、`session_not_found` 等）。
