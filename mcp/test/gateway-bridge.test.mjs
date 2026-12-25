import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import fsp from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { createGatewayServer } from "../src/gateway-server.js";
import { MCP_ROOT, callToolWithSkillActivation } from "./helpers.mjs";
import { makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";

const BRIDGE_BIN = path.join(MCP_ROOT, "bin", "pae-bridge.js");

function waitMarker(child, marker) {
  return new Promise((resolve, reject) => {
    let output = "";
    const timer = setTimeout(() => reject(new Error("本地数据桥启动超时\n" + output)), 15000);
    child.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.once("close", (code) => {
      clearTimeout(timer);
      reject(new Error("本地数据桥提前退出，退出码 " + code + "\n" + output));
    });
    const consume = (chunk) => {
      output = (output + chunk).slice(-6000);
      const line = output.split(/\r?\n/).find((item) => item.startsWith(marker));
      if (!line) return;
      clearTimeout(timer);
      resolve(JSON.parse(line.slice(marker.length)));
    };
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", consume);
    child.stderr.on("data", consume);
  });
}

async function connect(url, deviceId) {
  const client = new Client({ name: "gateway-bridge-test", version: "1.0.0" });
  const transport = new StreamableHTTPClientTransport(new URL(url), {
    requestInit: { headers: { "x-pae-device": deviceId } },
  });
  await client.connect(transport);
  return { client, transport };
}

function bridgeEnvironment(gatewayUrl, root, name) {
  return {
    ...process.env,
    PAE_BRIDGE_GATEWAY_URL: gatewayUrl,
    PAE_BRIDGE_NAME: name,
    PAE_BRIDGE_STATE_FILE: path.join(root, ".pae-bridge.json"),
    PAE_BRIDGE_CLIENT_CONFIG_FILE: path.join(root, ".pae-bridge-mcp.json"),
    PAE_MCP_COMMUNITY_STATE_URL: "",
    PAE_MCP_WEB_URL: "",
  };
}

function initBridge(gatewayUrl, root, name) {
  const child = spawn(process.execPath, [BRIDGE_BIN, "init"], {
    cwd: MCP_ROOT,
    env: bridgeEnvironment(gatewayUrl, root, name),
    stdio: ["ignore", "pipe", "pipe"],
  });
  return child;
}

function runBridge(gatewayUrl, dataRoot, name, extraEnv = {}) {
  const child = spawn(process.execPath, [BRIDGE_BIN, "run"], {
    cwd: MCP_ROOT,
    env: {
      ...bridgeEnvironment(gatewayUrl, dataRoot, name),
      PAE_MCP_DATA_ROOT: dataRoot,
      PAE_BRIDGE_LOCAL_HOST: "127.0.0.1",
      PAE_BRIDGE_LOCAL_PORT: "0",
      PAE_PRIMARY_FRONTEND_URL: "",
      ...extraEnv,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  return child;
}

test("统一前端入口写入永久身份，后续启动无需重复传参", async (t) => {
  const root = await makeTempRoot();
  const gateway = await createGatewayServer({ host: "127.0.0.1", port: 0 });
  let init;
  let first;
  let second;
  t.after(async () => {
    await stopBridge(first);
    await stopBridge(second);
    await stopBridge(init);
    await gateway.close();
    await removeTempRoot(root);
  });

  init = initBridge(gateway.baseUrl, root, "持久化入口测试");
  await waitMarker(init, "PAE_BRIDGE_INITIALIZED ");
  first = runBridge(gateway.baseUrl, root, "持久化入口测试", {
    PAE_PRIMARY_FRONTEND_URL: "http://127.0.0.1:3000",
  });
  const firstReady = await waitMarker(first, "PAE_BRIDGE_READY ");
  assert.match(firstReady.workbenchUrl, /^http:\/\/127\.0\.0\.1:\d+\/$/);
  await stopBridge(first);
  first = null;

  const identity = JSON.parse(
    await fsp.readFile(path.join(root, ".pae-bridge.json"), "utf8"),
  );
  assert.equal(identity.primaryFrontendUrl, "http://127.0.0.1:3000");
  second = runBridge(gateway.baseUrl, root, "持久化入口测试", {
    PAE_PRIMARY_FRONTEND_URL: "",
  });
  const secondReady = await waitMarker(second, "PAE_BRIDGE_READY ");
  assert.match(secondReady.workbenchUrl, /^http:\/\/127\.0\.0\.1:\d+\/$/);
});

async function stopBridge(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const closed = once(child, "close");
  child.kill();
  await closed;
}

async function startWebRelay() {
  const claims = new Set(["BRIDGE-CODE"]);
  const webToken = "bridge-web-session-token";
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {};
    const send = (status, value) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(value));
    };
    if (req.method === "POST" && url.pathname === "/api/v1/web-link/claim") {
      if (!claims.has(body.code)) return send(404, { ok: false, error: { code: "pair_code_invalid" } });
      claims.delete(body.code);
      return send(200, {
        ok: true,
        session_id: "web-session-1",
        agent_token: webToken,
        agent_name: "pae-bridge",
        selection_version: 1,
        status: "connected",
      });
    }
    if (req.headers["x-pae-link-token"] !== webToken) return send(401, { ok: false, error: { code: "unauthorized" } });
    if (req.method === "GET" && url.pathname === "/api/v1/web-link/sessions/web-session-1/state") {
      return send(200, {
        ok: true,
        session_id: "web-session-1",
        paired: true,
        status: "connected",
        browser_connected: true,
        selection_version: 1,
        context: {
          group_id: "web-group-1",
          group_name: "网页测试组",
          workbench: {
            ready: true,
            groups: [{
              id: "web-group-1",
              name: "网页测试组",
              sources: [{ type: "profiling", name: "web-profile" }],
            }],
          },
        },
        web_group_id: "web-group-1",
        binding: null,
        bindings: [],
        pair_expires_at: Math.floor(Date.now() / 1000) + 600,
      });
    }
    return send(404, { ok: false, error: { code: "not_found" } });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise((resolve) => {
      server.closeAllConnections?.();
      server.close(resolve);
    }),
  };
}

test("同一网关下两个本地数据桥自动获得独立通道，数据与资源互不串用", async (t) => {
  const rootA = await makeTempRoot();
  const rootB = await makeTempRoot();
  await writeManifest(rootA, "alpha-group", { name: "用户 A 的数据组" });
  await writeManifest(rootB, "beta-group", { name: "用户 B 的数据组" });
  const gateway = await createGatewayServer({ host: "127.0.0.1", port: 0 });
  let initA;
  let initB;
  let bridgeA;
  let bridgeB;
  let linkA;
  let linkB;
  t.after(async () => {
    if (linkA) await linkA.transport.close();
    if (linkB) await linkB.transport.close();
    await stopBridge(bridgeA);
    await stopBridge(bridgeB);
    await stopBridge(initA);
    await stopBridge(initB);
    await gateway.close();
    await removeTempRoot(rootA);
    await removeTempRoot(rootB);
  });

  initA = initBridge(gateway.baseUrl, rootA, "用户 A");
  initB = initBridge(gateway.baseUrl, rootB, "用户 B");
  const [initializedA, initializedB] = await Promise.all([
    waitMarker(initA, "PAE_BRIDGE_INITIALIZED "),
    waitMarker(initB, "PAE_BRIDGE_INITIALIZED "),
  ]);
  assert.notEqual(initializedA.deviceId, initializedB.deviceId);
  assert.equal(initializedA.mcpUrl, gateway.baseUrl + "/mcp");
  assert.equal(initializedB.mcpUrl, gateway.baseUrl + "/mcp");
  const clientConfig = JSON.parse(await fsp.readFile(path.join(rootA, ".pae-bridge-mcp.json"), "utf8"));
  assert.equal(clientConfig.mcpServers.pae.url, initializedA.mcpUrl);
  assert.equal(clientConfig.mcpServers.pae.headers["X-PAE-Device"], initializedA.deviceId);

  linkA = await connect(initializedA.mcpUrl, initializedA.deviceId);
  linkB = await connect(initializedB.mcpUrl, initializedB.deviceId);
  const listed = await linkA.client.listTools();
  assert.ok(listed.tools.some((tool) => tool.name === "list_data_groups"));
  assert.ok(listed.tools.some((tool) => tool.name === "refresh_community_daily"));

  const offline = await linkA.client.callTool({ name: "list_data_groups", arguments: {} });
  assert.equal(offline.isError, true);
  assert.equal(offline.structuredContent.error.code, "bridge_offline");

  bridgeA = runBridge(gateway.baseUrl, rootA, "用户 A");
  bridgeB = runBridge(gateway.baseUrl, rootB, "用户 B");
  const [readyA, readyB] = await Promise.all([
    waitMarker(bridgeA, "PAE_BRIDGE_READY "),
    waitMarker(bridgeB, "PAE_BRIDGE_READY "),
  ]);
  assert.equal(readyA.deviceId, initializedA.deviceId);
  assert.equal(readyB.deviceId, initializedB.deviceId);

  const workbench = await linkA.client.callTool({ name: "get_workbench", arguments: {} });
  assert.equal(workbench.isError, undefined, JSON.stringify(workbench.structuredContent));
  assert.equal(workbench.structuredContent.url, readyA.workbenchUrl);
  assert.equal(workbench.structuredContent.base_url, readyA.workbenchUrl);
  const localWorkbench = await fetch(workbench.structuredContent.url);
  assert.equal(localWorkbench.status, 200, "云网关返回的是用户电脑上的本地工作台");
  const blockedLocalMcp = await fetch(new URL("/mcp", readyA.workbenchUrl));
  assert.equal(blockedLocalMcp.status, 404, "本地数据桥不能提供 MCP 入口");
  const localHealth = await fetch(new URL("/healthz", readyA.workbenchUrl)).then((response) => response.json());
  assert.equal(localHealth.endpoint, null, "本地数据桥健康检查不应声明 MCP 端点");
  const localMounts = await linkA.client.callTool({ name: "get_workbench_mounts", arguments: {} });
  assert.equal(localMounts.isError, undefined, JSON.stringify(localMounts.structuredContent));
  assert.equal(localMounts.structuredContent.configured, true);
  assert.deepEqual(
    localMounts.structuredContent.groups.map((group) => group.group),
    ["alpha-group"],
    "工作台挂载清单必须由本地数据桥返回",
  );

  const [groupsA, groupsB] = await Promise.all([
    linkA.client.callTool({ name: "list_data_groups", arguments: {} }),
    linkB.client.callTool({ name: "list_data_groups", arguments: {} }),
  ]);
  assert.equal(groupsA.isError, undefined, JSON.stringify(groupsA.structuredContent));
  assert.equal(groupsB.isError, undefined, JSON.stringify(groupsB.structuredContent));
  assert.deepEqual(
    groupsA.structuredContent.groups.map((group) => group.group),
    ["alpha-group"],
  );
  assert.deepEqual(
    groupsB.structuredContent.groups.map((group) => group.group),
    ["beta-group"],
  );

  const foreign = await callToolWithSkillActivation(
    linkA.client,
    "get_host_analyzer",
    { group: "beta-group" },
  );
  assert.equal(foreign.isError, true);
  assert.equal(foreign.structuredContent.error.code, "missing_group");

  const hostPage = await callToolWithSkillActivation(linkA.client, "get_host_analyzer", {});
  assert.equal(hostPage.isError, undefined, JSON.stringify(hostPage.structuredContent));
  const resource = await linkA.client.readResource({ uri: hostPage.structuredContent.artifact.uri });
  assert.match(resource.contents[0].text, /Host/);

  await linkA.transport.close();
  linkA = null;
  await stopBridge(bridgeA);
  bridgeA = runBridge(gateway.baseUrl, rootA, "用户 A");
  const restarted = await waitMarker(bridgeA, "PAE_BRIDGE_READY ");
  assert.equal(restarted.deviceId, readyA.deviceId, "数据桥重启后应沿用原设备身份");
  linkA = await connect(initializedA.mcpUrl, initializedA.deviceId);
  const afterRestart = await linkA.client.callTool({ name: "list_data_groups", arguments: {} });
  assert.deepEqual(afterRestart.structuredContent.groups.map((group) => group.group), ["alpha-group"]);

  const missingDevice = await fetch(gateway.baseUrl + "/mcp", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
      "x-pae-device": "not-a-real-device",
    },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
  });
  assert.equal(missingDevice.status, 401);
});

test("网关重启后保留永久设备身份，本地数据桥不需要重新配置", async (t) => {
  const root = await makeTempRoot();
  const stateFile = path.join(root, "gateway-channels.json");
  let gateway = await createGatewayServer({ host: "127.0.0.1", port: 0, stateFile });
  let initializer;
  let bridge;
  t.after(async () => {
    await stopBridge(bridge);
    await stopBridge(initializer);
    await gateway.close();
    await removeTempRoot(root);
  });

  initializer = initBridge(gateway.baseUrl, root, "持久通道用户");
  const first = await waitMarker(initializer, "PAE_BRIDGE_INITIALIZED ");
  bridge = runBridge(gateway.baseUrl, root, "持久通道用户");
  const firstRun = await waitMarker(bridge, "PAE_BRIDGE_READY ");
  assert.equal(firstRun.deviceId, first.deviceId);
  await stopBridge(bridge);
  await gateway.close();

  gateway = await createGatewayServer({ host: "127.0.0.1", port: 0, stateFile });
  bridge = runBridge(gateway.baseUrl, root, "持久通道用户");
  const second = await waitMarker(bridge, "PAE_BRIDGE_READY ");
  assert.equal(second.deviceId, first.deviceId);
  assert.equal(second.mcpUrl, gateway.baseUrl + "/mcp");
});

test("云端网页联动上下文随调用转发到本地数据桥", async (t) => {
  const root = await makeTempRoot();
  await writeManifest(root, "local-group", { name: "本地测试组" });
  const relay = await startWebRelay();
  const previousWebUrl = process.env.PAE_MCP_WEB_URL;
  process.env.PAE_MCP_WEB_URL = relay.url;
  const gateway = await createGatewayServer({ host: "127.0.0.1", port: 0 });
  let initializer;
  let bridge;
  let link;
  t.after(async () => {
    if (link) await link.transport.close();
    await stopBridge(bridge);
    await stopBridge(initializer);
    await gateway.close();
    await relay.close();
    if (previousWebUrl === undefined) delete process.env.PAE_MCP_WEB_URL;
    else process.env.PAE_MCP_WEB_URL = previousWebUrl;
    await removeTempRoot(root);
  });

  initializer = initBridge(gateway.baseUrl, root, "网页联动用户");
  const initialized = await waitMarker(initializer, "PAE_BRIDGE_INITIALIZED ");
  bridge = runBridge(gateway.baseUrl, root, "网页联动用户");
  await waitMarker(bridge, "PAE_BRIDGE_READY ");
  link = await connect(initialized.mcpUrl, initialized.deviceId);

  const paired = await link.client.callTool({ name: "pair_web_session", arguments: { code: "BRIDGE-CODE" } });
  assert.equal(paired.isError, undefined, JSON.stringify(paired.structuredContent));
  assert.equal(paired.structuredContent.status, "connected");

  const mounts = await link.client.callTool({ name: "get_workbench_mounts", arguments: {} });
  assert.equal(mounts.isError, undefined, JSON.stringify(mounts.structuredContent));
  assert.equal(mounts.structuredContent.configured, true);
  assert.equal(mounts.structuredContent.status, "connected");
  assert.equal(mounts.structuredContent.web_group_id, "web-group-1");
  assert.equal(mounts.structuredContent.workbench.groups[0].web_group_id, "web-group-1");
  assert.equal(mounts.structuredContent.workbench.groups[0].sources[0].name, "web-profile");
});
