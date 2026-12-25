import { spawn } from "node:child_process";
import { once } from "node:events";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const MCP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const BIN = path.join(MCP_ROOT, "test", "local-server-fixture.mjs");
export const TEST_HTTP_TOKEN = "pae-http-test";

function waitForHttp(child) {
  return new Promise((resolve, reject) => {
    let startupOutput = "";
    const timer = setTimeout(() => reject(new Error("MCP HTTP 测试服务启动超时")), 10000);
    child.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.once("close", (code) => {
      clearTimeout(timer);
      reject(new Error("MCP HTTP 测试服务启动失败，退出码 " + code + "\n" + startupOutput));
    });
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      startupOutput = (startupOutput + chunk).slice(-4000);
      const url = startupOutput.match(/已启动 (http:\/\/127\.0\.0\.1:\d+\/mcp)/)?.[1];
      if (url) {
        clearTimeout(timer);
        resolve(url);
      }
    });
  });
}

export async function connectServer({ env = {}, pairCode } = {}) {
  const child = spawn(process.execPath, [BIN], {
    env: {
      ...process.env,
      PAE_MCP_DATA_ROOT: "",
      PAE_MCP_GROUP: "",
      PAE_MCP_WEB_URL: "",
      ...env,
      PAE_MCP_HTTP_AUTH: "bearer",
      PAE_MCP_HTTP_HOST: "127.0.0.1",
      PAE_MCP_HTTP_PORT: "0",
      PAE_MCP_HTTP_TOKEN: TEST_HTTP_TOKEN,
    },
    stdio: ["ignore", "ignore", "pipe"],
  });
  const client = new Client({ name: "pae-mcp-test", version: "1.0.0" });
  async function close() {
    try {
      await client.close();
    } finally {
      if (child.pid && child.exitCode === null && child.signalCode === null) {
        const closed = once(child, "close");
        child.kill();
        await closed;
      }
    }
  }
  try {
    const url = await waitForHttp(child);
    await client.connect(new StreamableHTTPClientTransport(new URL(url), {
      requestInit: { headers: { Authorization: "Bearer " + TEST_HTTP_TOKEN } },
    }));
    if (pairCode) {
      const paired = await callTool(client, "pair_web_session", { code: pairCode });
      if (paired.result.isError) throw new Error("测试网页配对失败：" + paired.data?.error?.code);
    }
    return { client, transport: { close } };
  } catch (error) {
    await close();
    throw error;
  }
}

export async function callTool(client, name, args = {}) {
  const result = await callToolWithSkillActivation(client, name, args);
  const text = (result.content || []).filter((c) => c.type === "text").map((c) => c.text).join("\n");
  return { result, text, data: result.structuredContent };
}

export async function callToolWithSkillActivation(client, name, args = {}) {
  const result = await client.callTool({ name, arguments: args });
  const error = result.structuredContent?.error;
  if (!result.isError || error?.code !== "skill_not_activated") return result;
  const skillId = error.details?.required_skill;
  if (!skillId) return result;
  const activated = await client.callTool({ name: "activate_skill", arguments: { id: skillId } });
  if (activated.isError) return activated;
  return client.callTool({ name, arguments: args });
}

export function assertNoAbsolutePath(value, label) {
  const text = JSON.stringify(value);
  if (/[A-Za-z]:\\\\|\/Users\/|\/home\/|C:\\\\/.test(text)) {
    throw new Error(`${label} 回包泄漏了绝对路径: ${text.slice(0, 200)}`);
  }
}
