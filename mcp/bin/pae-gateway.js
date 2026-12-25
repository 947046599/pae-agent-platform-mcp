#!/usr/bin/env node
import { createGatewayServer } from "../src/gateway-server.js";

function value(flag, fallback = "") {
  const index = process.argv.indexOf(flag);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

let instance = null;
let stopping = false;

async function shutdown(signal) {
  if (stopping) return;
  stopping = true;
  process.stderr.write(`pae-gateway 收到 ${signal}，正在关闭\n`);
  try {
    if (instance) await instance.close();
    process.exit(0);
  } catch {
    process.exit(1);
  }
}

process.on("SIGTERM", () => { void shutdown("SIGTERM"); });
process.on("SIGINT", () => { void shutdown("SIGINT"); });

createGatewayServer({
  host: value("--host", process.env.PAE_GATEWAY_HOST || "127.0.0.1"),
  port: Number(value("--port", process.env.PAE_GATEWAY_PORT || "8787")),
  publicUrl: value("--public-url", process.env.PAE_GATEWAY_PUBLIC_URL || ""),
  stateFile: value("--state-file", process.env.PAE_GATEWAY_STATE_FILE || ""),
})
  .then((server) => {
    instance = server;
    process.stderr.write(`PAE_GATEWAY_READY ${JSON.stringify({ baseUrl: server.baseUrl, channels: server.channels.size })}\n`);
  })
  .catch((error) => {
    process.stderr.write(`pae-gateway 启动失败：${error.message}\n`);
    process.exit(1);
  });
