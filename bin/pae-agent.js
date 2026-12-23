#!/usr/bin/env node
import { initLocalAgent, runLocalAgent } from "../src/local-agent.js";

function value(flag, fallback = "") {
  const index = process.argv.indexOf(flag);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

let instance = null;
let stopping = false;

async function shutdown(signal) {
  if (stopping) return;
  stopping = true;
  process.stderr.write(`pae-agent 收到 ${signal}，正在关闭\n`);
  try {
    if (instance) await instance.close();
    process.exit(0);
  } catch {
    process.exit(1);
  }
}

const common = {
  gatewayUrl: value("--gateway-url", process.env.PAE_AGENT_GATEWAY_URL || ""),
  agentName: value("--name", process.env.PAE_AGENT_NAME || "PAE Agent"),
  stateFile: value("--state-file", process.env.PAE_AGENT_STATE_FILE || ""),
  clientConfigFile: value("--client-config-file", process.env.PAE_AGENT_CLIENT_CONFIG_FILE || ""),
};
const command = process.argv[2] || "";

if (command === "init") {
  initLocalAgent(common)
    .then((result) => {
      process.stderr.write(`PAE_AGENT_INITIALIZED ${JSON.stringify(result)}\n`);
    })
    .catch((error) => {
      process.stderr.write(`pae-agent init 失败：${error.message}\n`);
      process.exit(1);
    });
} else if (command === "run") {
  const dataRoot = value("--data-root", process.env.PAE_MCP_DATA_ROOT || "");
  if (dataRoot) process.env.PAE_MCP_DATA_ROOT = dataRoot;
  process.on("SIGTERM", () => { void shutdown("SIGTERM"); });
  process.on("SIGINT", () => { void shutdown("SIGINT"); });
  runLocalAgent({
    ...common,
    localHost: value("--local-host", process.env.PAE_AGENT_LOCAL_HOST || "127.0.0.1"),
    localPort: Number(value("--local-port", process.env.PAE_AGENT_LOCAL_PORT || "8790")),
    workbenchUrl: value("--workbench-url", process.env.PAE_AGENT_WORKBENCH_URL || ""),
  })
    .then((agent) => {
      instance = agent;
      process.stderr.write(`PAE_AGENT_READY ${JSON.stringify({
        deviceId: agent.deviceId,
        mcpUrl: agent.mcpUrl,
        headers: agent.headers,
        workbenchUrl: agent.workbenchUrl,
      })}\n`);
    })
    .catch((error) => {
      process.stderr.write(`pae-agent 启动失败：${error.message}\n`);
      process.exit(1);
    });
} else {
  process.stderr.write("用法：pae-agent <init|run> [--gateway-url URL] [--data-root 目录]\n");
  process.exit(1);
}
