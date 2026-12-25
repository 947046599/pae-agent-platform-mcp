#!/usr/bin/env node
import path from "node:path";
import { initLocalBridge, runLocalBridge } from "../src/local-bridge.js";

function value(flag, fallback = "") {
  const index = process.argv.indexOf(flag);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

function values(flag) {
  const found = [];
  for (let index = 2; index < process.argv.length; index += 1) {
    if (process.argv[index] === flag && process.argv[index + 1] && !process.argv[index + 1].startsWith("--")) {
      found.push(process.argv[index + 1]);
      index += 1;
    } else if (process.argv[index].startsWith(`${flag}=`)) {
      found.push(process.argv[index].slice(flag.length + 1));
    }
  }
  return found;
}

let instance = null;
let stopping = false;

async function shutdown(signal) {
  if (stopping) return;
  stopping = true;
  process.stderr.write(`pae-bridge 收到 ${signal}，正在关闭\n`);
  try {
    if (instance) await instance.close();
    process.exit(0);
  } catch {
    process.exit(1);
  }
}

const common = {
  gatewayUrl: value("--gateway-url", process.env.PAE_BRIDGE_GATEWAY_URL || ""),
  bridgeName: value("--name", process.env.PAE_BRIDGE_NAME || "PAE Bridge"),
  stateFile: value("--state-file", process.env.PAE_BRIDGE_STATE_FILE || ""),
  clientConfigFile: value("--client-config-file", process.env.PAE_BRIDGE_CLIENT_CONFIG_FILE || ""),
};
const command = process.argv[2] || "";

if (command === "init") {
  initLocalBridge(common)
    .then((result) => {
      process.stderr.write(`PAE_BRIDGE_INITIALIZED ${JSON.stringify(result)}\n`);
    })
    .catch((error) => {
      process.stderr.write(`pae-bridge init 失败：${error.message}\n`);
      process.exit(1);
    });
} else if (command === "run") {
  const dataRoot = value("--data-root", process.env.PAE_MCP_DATA_ROOT || "");
  if (dataRoot) process.env.PAE_MCP_DATA_ROOT = dataRoot;
  const referenceRoots = values("--reference-root");
  if (referenceRoots.length) process.env.PAE_BRIDGE_REFERENCE_ROOTS = referenceRoots.join(path.delimiter);
  process.on("SIGTERM", () => { void shutdown("SIGTERM"); });
  process.on("SIGINT", () => { void shutdown("SIGINT"); });
  runLocalBridge({
    ...common,
    localHost: value("--local-host", process.env.PAE_BRIDGE_LOCAL_HOST || "127.0.0.1"),
    localPort: Number(value("--local-port", process.env.PAE_BRIDGE_LOCAL_PORT || "8790")),
    workbenchUrl: value("--workbench-url", process.env.PAE_BRIDGE_WORKBENCH_URL || ""),
    primaryFrontendUrl: value("--primary-frontend-url", process.env.PAE_PRIMARY_FRONTEND_URL || ""),
  })
    .then((bridge) => {
      instance = bridge;
      process.stderr.write(`PAE_BRIDGE_READY ${JSON.stringify({
        deviceId: bridge.deviceId,
        mcpUrl: bridge.mcpUrl,
        headers: bridge.headers,
        workbenchUrl: bridge.workbenchUrl,
      })}\n`);
    })
    .catch((error) => {
      process.stderr.write(`pae-bridge 启动失败：${error.message}\n`);
      process.exit(1);
    });
} else {
  process.stderr.write("用法：pae-bridge <init|run> [--gateway-url URL] [--data-root 目录] [--reference-root 目录]\n");
  process.exit(1);
}
