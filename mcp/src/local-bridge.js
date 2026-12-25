import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { createHttpServer } from "./http-server.js";
import { callTool } from "./server.js";
import { readRegisteredResource } from "./tools/model-structure.js";
import { safeErrorMessage } from "./errors.js";
import { newWebLinkContext, runWithWebLinkContext } from "./lib/web-link.js";
import { configureReferenceRootStore, listReferenceRoots } from "./reference-roots.js";

function identityPath(configured) {
  return configured || path.join(os.homedir(), ".pae-bridge", "identity.json");
}

function clientConfigPath(configured, stateFile) {
  return configured || path.join(path.dirname(stateFile), "mcp.json");
}

function bridgeHeaders(credential) {
  return {
    "x-pae-bridge-id": credential.deviceId,
    "x-pae-bridge-secret": credential.secret,
    "content-type": "application/json",
  };
}

async function readCredential(stateFile) {
  try {
    const saved = JSON.parse(await fsp.readFile(stateFile, "utf8"));
    const deviceId = String(saved.deviceId || saved.channelId || "");
    if (deviceId && typeof saved.secret === "string") {
      return { ...saved, deviceId };
    }
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  return null;
}

async function saveJson(filename, value) {
  await fsp.mkdir(path.dirname(filename), { recursive: true });
  const temporary = filename + ".pending-" + Date.now();
  await fsp.writeFile(temporary, JSON.stringify(value, null, 2), { mode: 0o600 });
  await fsp.rename(temporary, filename);
}

async function registerDevice(gatewayUrl, credential, profile) {
  const response = await fetch(gatewayUrl + "/bridge/register", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      ...(credential ? { deviceId: credential.deviceId, secret: credential.secret } : {}),
      ...profile,
    }),
    signal: AbortSignal.timeout(15_000),
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload?.ok) {
    throw new Error(payload?.message || `设备登记失败（HTTP ${response.status}）`);
  }
  return {
    deviceId: String(payload.deviceId),
    secret: String(payload.secret),
    gatewayUrl,
    mcpUrl: String(payload.mcpUrl),
    headers: payload.headers || { "X-PAE-Device": String(payload.deviceId) },
  };
}

function writeConfig(mcpUrl, headers) {
  return {
    mcpServers: {
      pae: {
        type: "http",
        url: mcpUrl,
        headers,
      },
    },
  };
}

export async function initLocalBridge(options = {}) {
  const gatewayUrl = String(options.gatewayUrl || "").replace(/\/+$/, "");
  if (!gatewayUrl) throw new Error("缺少网关地址");
  const stateFile = identityPath(options.stateFile);
  const saved = await readCredential(stateFile);
  if (saved?.gatewayUrl && saved.gatewayUrl !== gatewayUrl) {
    throw new Error("该设备已绑定其他网关地址；如需更换服务器，请使用新的设备身份");
  }
  const registered = await registerDevice(gatewayUrl, saved, {
    bridgeName: String(options.bridgeName || saved?.bridgeName || "PAE Bridge"),
    workbenchUrl: saved?.workbenchUrl || "",
  });
  const credential = {
    deviceId: registered.deviceId,
    secret: registered.secret,
    gatewayUrl,
    bridgeName: String(options.bridgeName || saved?.bridgeName || "PAE Bridge"),
    createdAt: saved?.createdAt || new Date().toISOString(),
    ...(saved?.primaryFrontendUrl ? { primaryFrontendUrl: saved.primaryFrontendUrl } : {}),
  };
  await saveJson(stateFile, credential);
  const clientConfigFile = clientConfigPath(options.clientConfigFile, stateFile);
  await saveJson(clientConfigFile, writeConfig(registered.mcpUrl, registered.headers));
  return {
    deviceId: credential.deviceId,
    mcpUrl: registered.mcpUrl,
    headers: registered.headers,
    clientConfigFile,
    identityFile: stateFile,
  };
}

async function postResult(gatewayUrl, credential, id, value) {
  const response = await fetch(
    gatewayUrl + `/bridge/${encodeURIComponent(credential.deviceId)}/result`,
    {
      method: "POST",
      headers: bridgeHeaders(credential),
      body: JSON.stringify({ id, value }),
      signal: AbortSignal.timeout(30_000),
    },
  );
  if (!response.ok) throw new Error(`本地数据桥回传结果失败（HTTP ${response.status}）`);
}

async function executeJob(job) {
  if (job.kind === "resource") {
    try {
      return { ok: true, value: await readRegisteredResource(job.uri) };
    } catch (error) {
      return { ok: false, error: { message: safeErrorMessage(error) } };
    }
  }
  if (job.webLink) {
    const context = {
      ...newWebLinkContext(),
      webUrl: typeof job.webLink.webUrl === "string" ? job.webLink.webUrl : null,
      activeSession: job.webLink.activeSession ? { ...job.webLink.activeSession } : null,
    };
    return runWithWebLinkContext(context, () => callTool(job.name, job.args));
  }
  return callTool(job.name, job.args);
}

export async function runLocalBridge(options = {}) {
  const dataRoot = String(process.env.PAE_MCP_DATA_ROOT || "").trim();
  if (!dataRoot) throw new Error("本地数据桥必须配置 PAE_MCP_DATA_ROOT");
  const stateFile = identityPath(options.stateFile);
  configureReferenceRootStore(path.join(path.dirname(stateFile), "reference-roots.json"));
  await listReferenceRoots({ includePaths: true });
  const saved = await readCredential(stateFile);
  if (!saved) throw new Error("未找到永久设备身份；请先运行 pae-bridge init");
  const gatewayUrl = String(options.gatewayUrl || saved.gatewayUrl || "").replace(/\/+$/, "");
  if (!gatewayUrl) throw new Error("永久设备身份缺少网关地址");
  const primaryFrontendUrl = String(
    options.primaryFrontendUrl
    || process.env.PAE_PRIMARY_FRONTEND_URL
    || saved.primaryFrontendUrl
    || "",
  ).trim();

  const localServer = options.localServer || await createHttpServer({
    host: options.localHost || "127.0.0.1",
    port: options.localPort ?? 8790,
    authMode: "none",
    mcpEnabled: false,
    primaryFrontendUrl,
  });
  const localPort = localServer.port;
  const workbenchUrl = options.workbenchUrl
    || (primaryFrontendUrl ? `http://127.0.0.1:${localPort}/` : `http://127.0.0.1:${localPort}/workbench`);
  let registered;
  try {
    registered = await registerDevice(gatewayUrl, saved, {
      bridgeName: String(options.bridgeName || saved.bridgeName || "PAE Bridge"),
      workbenchUrl,
    });
  } catch (error) {
    await localServer.close();
    throw error;
  }
  const credential = {
    ...saved,
    deviceId: registered.deviceId,
    gatewayUrl,
    workbenchUrl,
    ...(primaryFrontendUrl ? { primaryFrontendUrl } : {}),
  };
  await saveJson(stateFile, credential);
  let running = true;
  let activePoll = null;

  async function pollLoop() {
    while (running) {
      activePoll = new AbortController();
      try {
        const response = await fetch(
          gatewayUrl + `/bridge/${encodeURIComponent(credential.deviceId)}/poll`,
          {
            headers: { "x-pae-bridge-secret": credential.secret },
            signal: activePoll.signal,
          },
        );
        if (response.status === 204) continue;
        if (!response.ok) throw new Error(`本地数据桥轮询失败（HTTP ${response.status}）`);
        const job = await response.json();
        void executeJob(job)
          .then((value) => postResult(gatewayUrl, credential, job.id, value))
          .catch((error) => process.stderr.write(`pae-bridge job error: ${safeErrorMessage(error)}\n`));
      } catch {
        if (!running) break;
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    }
  }

  const polling = pollLoop();
  return {
    deviceId: credential.deviceId,
    mcpUrl: registered.mcpUrl,
    headers: registered.headers,
    workbenchUrl,
    localPort,
    localServer,
    async close() {
      running = false;
      activePoll?.abort();
      await polling;
      await localServer.close();
    },
  };
}

