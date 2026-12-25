# 云端网关与本地数据桥

多个用户连接同一台云端服务，同时把分析数据留在各自电脑。用户不需要登录，也不需要手工输入连接码；每台电脑只在首次准备时生成一次永久设备身份。

## 固定关系

所有用户的云端 MCP 地址相同：

```text
https://pae.example.com/mcp
```

客户端配置通过请求头指定自己的永久设备：

```text
X-PAE-Device: 自动生成的永久设备 ID
```

MCP 的 `Mcp-Session-Id` 只表示一次协议会话，不参与设备路由。用户重连、重启客户端、重启数据桥或重启网关都不会生成新的设备身份。

## 初始化一次

用户电脑先执行：

```powershell
pae-bridge init --gateway-url https://pae.example.com
```

`init` 不启动后台服务，只完成：

1. 向云端登记永久设备。
2. 把数据桥专用凭证保存到 `~/.pae-bridge/identity.json`。
3. 生成可直接导入 MCP 客户端的 `~/.pae-bridge/mcp.json`。
4. 输出初始化结果：

```text
PAE_BRIDGE_INITIALIZED {"deviceId":"...","mcpUrl":"https://pae.example.com/mcp","headers":{"X-PAE-Device":"..."},"clientConfigFile":"..."}
```

生成的客户端配置类似：

```json
{
  "mcpServers": {
    "pae": {
      "type": "http",
      "url": "https://pae.example.com/mcp",
      "headers": {
        "X-PAE-Device": "永久设备 ID"
      }
    }
  }
}
```

用户把这个配置放入 MCP 客户端一次即可。Codex 可转换成：

```toml
[mcp_servers.pae]
url = "https://pae.example.com/mcp"
http_headers = { X-PAE-Device = "永久设备 ID" }
```

## 以后启动数据桥

```powershell
$env:PAE_MCP_DATA_ROOT = 'D:\PAE数据'
pae-bridge run
```

`run` 读取已有设备身份并连接云端，不再登记新身份。数据桥启动后输出：

```text
PAE_BRIDGE_READY {"deviceId":"...","mcpUrl":"https://pae.example.com/mcp","workbenchUrl":"http://127.0.0.1:8790/workbench"}
```

需要引用大型 Profiling 时，直接在工作台点击“引用已有 Profiling 目录”，系统目录选择器会把用户选择的实际目录登记为本机只读授权根：

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8790
```

选择结果保存在用户电脑的 `~/.pae-bridge/reference-roots.json`，重启后仍然有效，不需要 `--reference-root`。数据组只保存根 ID、相对路径和显示名，分析直接读取原位置，不复制文件。绝对路径不会返回到页面或云端；路径穿越和越界符号链接会被拒绝。高级部署仍可使用可重复的 `--reference-root`。

本地工作台直接访问用户电脑上的 `D:\PAE数据`。

## 统一原平台页面入口

如果用户电脑上同时运行原平台前端，可以让数据桥代理原页面，让浏览器和 MCP 使用同一份当前页面上下文：

```powershell
$env:PAE_PRIMARY_FRONTEND_URL = 'http://127.0.0.1:3000'
pae-bridge run --data-root D:\PAE数据 --local-port 8790 --primary-frontend-url http://127.0.0.1:3000
```

此时 `http://127.0.0.1:8790/` 会把原页面请求代理到 `PAE_PRIMARY_FRONTEND_URL`，并向页面注入只读上下文上报脚本。页面切换、参数变化和结果更新会自动写入 `/local-api/context`，MCP 的 `get_analysis_context` 可直接读取当前原页面状态，不需要配对码。

配置后 `get_workbench` 返回统一入口，`/workbench` 仍保留为独立数据源管理入口。统一入口只监听本机回环地址，不向公网暴露。

## 先配置 MCP、后启动数据桥

可以先执行一次 `init` 并配置 MCP，之后不立即运行数据桥。此时：

- MCP 客户端仍可连接统一云端地址。
- 社区日报、模型结构、使用说明等公共工具正常使用。
- 需要读取本机文件的工具返回 `bridge_offline`。
- 之后执行 `pae-bridge run`，原 MCP 配置无需修改即可使用本地数据。

## 启动云端网关

```powershell
$env:PAE_GATEWAY_HOST = '0.0.0.0'
$env:PAE_GATEWAY_PORT = '8787'
$env:PAE_GATEWAY_PUBLIC_URL = 'https://pae.example.com'
$env:PAE_GATEWAY_STATE_FILE = '/srv/pae-gateway/devices.json'
npm run start:gateway
```

网关状态文件只保存永久设备 ID、数据桥凭证哈希和设备登记信息，不保存数据桥原始凭证、用户文件或分析结果。

## 数据隔离

-数据桥直接读取 `PAE_MCP_DATA_ROOT`，云端不访问用户目录。
- MCP 请求头和数据桥回传请求头必须匹配同一个永久设备。
- MCP 会话创建后不能切换到其他设备。
- 不同用户即使创建同名数据组，也位于不同电脑的不同目录。
- 云端只保存在线连接、MCP 会话和等待中的调用，不持久化分析内容。

##数据桥与网关断线

-数据桥自动重新连接，不更换设备 ID。
- MCP 客户端断线后重新连接，仍使用原配置。
- 网关重启后从状态文件恢复永久设备，数据桥重连后继续使用原身份。
- 同一设备的多个 MCP 会话访问同一台数据桥；不同设备之间完全隔离。

## 反向代理

```nginx
location = /mcp {
  proxy_pass http://127.0.0.1:8787;
  proxy_http_version 1.1;
  proxy_buffering off;
  proxy_read_timeout 3600s;
}

location /bridge/ {
  proxy_pass http://127.0.0.1:8787;
  proxy_http_version 1.1;
  proxy_buffering off;
  proxy_read_timeout 120s;
}
```

不需要 WebSocket，也不需要为数据桥开放公网入站端口。
