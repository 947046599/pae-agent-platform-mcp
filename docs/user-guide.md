# PAE MCP 用户使用说明

本文面向在自己的电脑上使用 PAE MCP 的用户。用户只需要安装或取得 PAE Agent，并在 MCP 客户端配置一次；Profiling、日志、数据组和分析结果始终保存在自己的电脑。

## 第一次使用

### 1. 初始化永久设备

在用户电脑上执行一次：

```powershell
pae-agent init --gateway-url https://pae.example.com
```

将示例中的 `https://pae.example.com` 换成管理员提供的 PAE 服务地址。

初始化会生成：

- 永久设备身份：`~/.pae-agent/identity.json`
- MCP 客户端配置：`~/.pae-agent/mcp.json`

设备身份只需要生成一次。以后重启 Agent、重启电脑或重新连接网络都不需要再次初始化。

### 2. 把配置加入 MCP 客户端

Agent 生成的通用 JSON 配置类似：

```json
{
  "mcpServers": {
    "pae": {
      "type": "http",
      "url": "https://pae.example.com/mcp",
      "headers": {
        "X-PAE-Device": "初始化时自动生成的设备 ID"
      }
    }
  }
}
```

所有用户使用相同的云端 MCP 地址。不同用户的区别只在自动生成的 `X-PAE-Device` 请求头中，用户不需要理解或修改它。

#### Codex

将配置加入 Codex 配置文件：

```toml
[mcp_servers.pae]
url = "https://pae.example.com/mcp"
http_headers = { X-PAE-Device = "初始化时自动生成的设备 ID" }
```

#### Cursor、Claude Code 等 JSON 配置客户端

直接使用 `~/.pae-agent/mcp.json` 中对应的 `mcpServers.pae` 配置。

配置完成后不需要再次修改。客户端断线重连、关闭重开都会继续使用同一台电脑的设备身份。

### 3. 打开 Agent

日常使用时执行：

```powershell
pae-agent run --data-root D:\PAE数据 --local-port 8790
```

- `--data-root` 是存放 Profiling、日志、trace 和数据组的本地目录。
- `--local-port` 是本地工作台端口；不指定时默认为 `8790`。

Agent 启动后会自动连接云端。MCP 客户端不需要重新配置。

## 打开本地工作台

Agent 运行时，在浏览器打开：

```text
http://127.0.0.1:8790/workbench
```

如果启动时修改了 `--local-port`，请把地址中的端口一起替换。

工作台支持：

- 创建和管理本地数据组。
- 添加 Profiling、服务日志、请求分布图、实测结果和 Host CPU 文件。
- AI 负载分析、显存计算、调度仿真、Host 分析和模型结构分析。
- 社区日报查询。

所有上传和分析操作都在这台电脑上完成。

## 通过云端 MCP 打开远程工作台

当 MCP 以 Bearer 鉴权运行在服务器上时，Agent 调用 `get_workbench` 会得到：

```json
{
  "url": "https://pae.example.com/workbench#ticket=短期一次性票据",
  "base_url": "https://pae.example.com/workbench"
}
```

Agent 只需要把 `url` 返回给用户或交给客户端打开。浏览器会自动用票据换取 HttpOnly 会话 Cookie，并立即从地址栏移除票据；用户不需要再次填写访问令牌，Agent 也不需要具备点击、输入等浏览器控制能力。

`base_url` 仅供程序拼接 `/state`、`/upload` 等接口路径，不应作为人工打开的登录链接。

## 先配置 MCP、后启动 Agent

可以先执行一次 `pae-agent init` 并配置 MCP，不必立即运行 Agent。

- 社区日报、模型结构、使用说明等公共工具可以直接使用。
- 需要读取本地文件的工具会返回“本地 Agent 当前不在线”。
- 之后执行 `pae-agent run`，原 MCP 配置不需要修改。

## 数据保存在哪里

用户文件只保存在 `--data-root` 指定的目录，例如：

```text
D:\PAE数据
```

永久设备身份单独保存在：

```text
~/.pae-agent/identity.json
```

因此修改 `--data-root` 不会改变设备身份，也不需要重新配置 MCP。

云端不会保存用户的 Profiling、服务日志、Host trace、数据组或分析结果。

## 常见问题

### 提示“未找到永久设备身份”

说明当前电脑还没有初始化，或者 `~/.pae-agent/identity.json` 被删除。重新执行：

```powershell
pae-agent init --gateway-url https://pae.example.com
```

如果设备身份已经丢失，云端会生成新的永久设备，需要同步更新 MCP 配置。

### 提示“本地 Agent 当前不在线”

MCP 配置仍然有效，但用户电脑上的 Agent 没有运行。执行：

```powershell
pae-agent run --data-root D:\PAE数据 --local-port 8790
```

### 更换数据目录

可以修改 `--data-root` 指向新的目录。永久设备身份不随目录变化，MCP 配置无需修改。

### 本地端口被占用

修改启动端口：

```powershell
pae-agent run --data-root D:\PAE数据 --local-port 8791
```

MCP 配置不需要修改。工作台地址改为 `http://127.0.0.1:8791/workbench`。

### 更换服务器地址

永久设备初始化时会绑定服务地址。更换服务器域名前，应先保留旧域名跳转，或者由管理员重新分配设备身份。不要在身份文件已存在时直接把 `--gateway-url` 改成另一个服务地址。

### 能不能在另一台电脑使用同一份 MCP 配置

不建议。`X-PAE-Device` 对应用户最初初始化的那台电脑。复制到另一台电脑会继续请求原电脑上的 Agent，而不是使用新电脑的数据。新电脑应重新执行一次 `pae-agent init`，得到独立的设备配置。

## 查看版本和帮助

```powershell
pae-agent
```

当前命令会显示 `init` 和 `run` 的基本用法。
