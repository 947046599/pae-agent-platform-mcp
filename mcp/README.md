# PAE MCP 云端网关

PAE MCP 只提供“云端网关 + 本地数据桥”模式。多个用户使用同一个云端 MCP 地址，但每台电脑的永久设备身份、数据根、数据组、工作台状态和分析结果都相互隔离。

```text
用户 MCP 客户端
    │ 统一地址 /mcp + 自动生成的 X-PAE-Device
    ▼
云端 pae-gateway
    │ 按固定设备身份转发
    ▼
用户电脑上的 pae-bridge ──> 用户电脑本地文件与工作台
```

云端不读取用户目录，也不保存 Profiling、日志、trace、数据组或分析结果。

## 部署云端网关

需要 Node.js 22 或更新版本。

```powershell
npm ci
$env:PAE_GATEWAY_HOST = '0.0.0.0'
$env:PAE_GATEWAY_PORT = '8787'
$env:PAE_GATEWAY_PUBLIC_URL = 'https://pae.example.com'
$env:PAE_GATEWAY_STATE_FILE = '/srv/pae-gateway/devices.json'
npm start
```

主要入口：

- 统一 MCP：`/mcp`
-数据桥注册与控制：`/bridge/*`
- 健康检查：`/healthz`

`npm start` 等价于 `npm run start:gateway`。容器部署会使用 `Dockerfile` 中的 `pae-gateway` 入口，并将通道状态持久化到 `/data/gateway-state.json`。

## 配置用户电脑

每台电脑只需要初始化一次永久设备：

```powershell
pae-bridge init --gateway-url https://pae.example.com
```

该命令返回并写入：

- 永久设备身份：`~/.pae-bridge/identity.json`
- 一次性 MCP 配置：`~/.pae-bridge/mcp.json`

生成的配置指向统一的 `https://pae.example.com/mcp`，并通过自动生成的 `X-PAE-Device` 请求头绑定这台电脑。用户配置一次后，重启客户端、数据桥或网关都不需要重新配置。

日常启动：

```powershell
pae-bridge run --data-root D:\PAE数据 --local-port 8790 --primary-frontend-url https://pae.example.com
```

本地工作台：

```text
http://127.0.0.1:8790/
```

`--primary-frontend-url` 只需在首次切换到统一入口时传入；配置会写入这台电脑的永久设备身份，后续重启不需要重复携带。未配置该地址时，`/workbench` 仍作为独立数据源管理入口保留。

大型 Profiling 不需要复制。在工作台点“引用已有 Profiling 目录”，本地数据桥会直接弹出系统目录选择器；选择实际的 Profiling 输出目录后立即完成只读引用，不需要预先配置 `--reference-root`，也不需要填写相对路径。选择结果保存在本机 `~/.pae-bridge/reference-roots.json`，重启后继续有效；数据组只保存本机根 ID、`.` 和显示名，不上传绝对路径。

数据桥主动连接云端，不需要公网 IP，也不需要开放入站端口。完整步骤见 [用户使用说明](docs/user-guide.md)。

## 用户隔离

- 同一个云端 MCP 地址服务所有用户。
- 每个数据桥自动得到独立、永久的设备身份。
- MCP 会话建立后绑定固定设备身份，不能切换到其他设备。
- 所有文件和分析在设备自己的 `PAE_MCP_DATA_ROOT` 中完成。
- 同名数据组属于不同电脑的独立目录。
- 云端只保留设备记录、在线连接和待完成调用。

部署细节见 [云端网关与本地数据桥](docs/bridge-gateway.md)，工具范围见 [能力清单](docs/capability-map.md)。

## 测试

```powershell
npm test
npm run lint
```

测试覆盖同一网关下两个数据桥的永久设备隔离、跨用户访问拒绝、资源转发、网关重启恢复，以及原有分析引擎与页面。
