# PAE MCP 用户使用说明

本文面向在自己的电脑上使用 PAE MCP 的用户。用户只需要安装或取得 PAE 数据桥，并在 MCP 客户端配置一次；Profiling、日志、数据组和分析结果始终保存在自己的电脑。

## 第一次使用

### 1. 初始化永久设备

在用户电脑上执行一次：

```powershell
pae-bridge init --gateway-url https://pae.example.com
```

将示例中的 `https://pae.example.com` 换成管理员提供的 PAE 服务地址。

初始化会生成：

- 永久设备身份：`~/.pae-bridge/identity.json`
- MCP 客户端配置：`~/.pae-bridge/mcp.json`

设备身份只需要生成一次。以后重启数据桥、重启电脑或重新连接网络都不需要再次初始化。

### 2. 把配置加入 MCP 客户端

数据桥生成的通用 JSON 配置类似：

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

直接使用 `~/.pae-bridge/mcp.json` 中对应的 `mcpServers.pae` 配置。

配置完成后不需要再次修改。客户端断线重连、关闭重开都会继续使用同一台电脑的设备身份。

### 3. 打开数据桥

日常使用时执行：

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8790 --primary-frontend-url https://pae.example.com
```

- `--data-root` 是存放 Profiling、日志、trace 和数据组的本地目录。
- `--local-port` 是本地工作台端口；不指定时默认为 `8790`。
- `--primary-frontend-url` 是原平台地址。第一次配置后会保存在永久设备身份中，后续启动不需要重复传入。

数据桥启动后会自动连接云端。MCP 客户端不需要重新配置。

## 引用大型 Profiling 目录

大型 Profiling 不需要上传、复制或预先配置授权根目录。数据桥正常启动后，在工作台或统一页面点击“引用已有 Profiling 目录”，系统会直接弹出文件夹选择器。选择存有 `ASCEND_PROFILER_OUTPUT` 或 `kernel_detail*.csv` 的实际 Profiling 目录即可。

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8790
```

系统选择器返回后直接挂载该目录，不再要求选择授权根或输入相对路径。授权记录保存在本机 `~/.pae-bridge/reference-roots.json`，重启数据桥后仍然有效。高级脚本或批量部署仍可继续使用可重复的 `--reference-root` 参数。

引用模式具有以下边界：

- 原始文件保留在用户电脑所选目录，不复制到数据组目录。
- 数据组清单只记录本机根目录 ID、相对路径和显示名，不记录绝对路径。
- Profiling 分析直接读取原始目录。
- 路径穿越和指向授权根之外的符号链接会被拒绝。
- 解除引用只修改数据组清单，不删除原始文件。
- 页面接口只返回授权根的显示名和随机 ID，不返回绝对路径。

## 打开本地工作台

数据桥运行时，在浏览器打开：

```text
http://127.0.0.1:8790/
```

如果启动时修改了 `--local-port`，请把地址中的端口一起替换。

统一入口会把原平台页面代理到本机，同时把页面上下文、数据组和分析结果接到本地数据桥。`/workbench` 仍保留为独立数据源管理入口；只有未配置 `--primary-frontend-url` 时才作为默认工作台。

工作台支持：

- 创建和管理本地数据组。
- 添加 Profiling、服务日志、请求分布图、实测结果和 Host CPU 文件。
- AI 负载分析、显存计算、调度仿真、Host 分析和模型结构分析。
- 社区日报查询。

所有上传和分析操作都在这台电脑上完成。

## 通过云端 MCP 获取本地工作台地址

数据桥调用 `get_workbench` 时，云端网关会把请求路由到当前设备身份对应的本地数据桥。返回的 `url` 是这台电脑自己的本地工作台，例如：

```json
{
  "url": "http://127.0.0.1:8790/",
  "base_url": "http://127.0.0.1:8790/"
}
```

本地工作台只监听 `127.0.0.1`，不需要登录或填写令牌。数据桥无论是否具备浏览器控制能力，都只需要把 `url` 返回给用户即可。

## 先配置 MCP、后启动数据桥

可以先执行一次 `pae-bridge init` 并配置 MCP，不必立即运行数据桥。

- 社区日报、模型结构、使用说明等公共工具可以直接使用。
- 需要读取本地文件的工具会返回“本地数据桥当前不在线”。
- 之后执行 `pae-bridge run`，原 MCP 配置不需要修改。

## 数据保存在哪里

用户文件只保存在 `--data-root` 指定的目录，例如：

```text
D:\PAE数据
```

永久设备身份单独保存在：

```text
~/.pae-bridge/identity.json
```

因此修改 `--data-root` 不会改变设备身份，也不需要重新配置 MCP。

云端不会保存用户的 Profiling、服务日志、Host trace、数据组或分析结果。

## 常见问题

### 提示“未找到永久设备身份”

说明当前电脑还没有初始化，或者 `~/.pae-bridge/identity.json` 被删除。重新执行：

```powershell
pae-bridge init --gateway-url https://pae.example.com
```

如果设备身份已经丢失，云端会生成新的永久设备，需要同步更新 MCP 配置。

### 提示“本地数据桥当前不在线”

MCP 配置仍然有效，但用户电脑上的数据桥没有运行。执行：

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8790
```

### 更换数据目录

可以修改 `--data-root` 指向新的目录。永久设备身份不随目录变化，MCP 配置无需修改。

### 本地端口被占用

修改启动端口：

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8791
```

MCP 配置不需要修改。工作台地址改为 `http://127.0.0.1:8791/workbench`。

### 更换服务器地址

永久设备初始化时会绑定服务地址。更换服务器域名前，应先保留旧域名跳转，或者由管理员重新分配设备身份。不要在身份文件已存在时直接把 `--gateway-url` 改成另一个服务地址。

### 能不能在另一台电脑使用同一份 MCP 配置

不建议。`X-PAE-Device` 对应用户最初初始化的那台电脑。复制到另一台电脑会继续请求原电脑上的数据桥，而不是使用新电脑的数据。新电脑应重新执行一次 `pae-bridge init`，得到独立的设备配置。

## 查看版本和帮助

```powershell
pae-bridge
```

当前命令会显示 `init` 和 `run` 的基本用法。
