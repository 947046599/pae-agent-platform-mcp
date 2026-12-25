import crypto from "node:crypto";
import fsp from "node:fs/promises";
import path from "node:path";
import { loadGroup } from "./groups.js";
import { callTool } from "./server.js";
import { upload } from "./workbench-http.js";
import {
  getProfilingSegmentAggregate,
  getProfilingSegmentPage,
  getProfilingSegmentPayload,
  getProfilingStore,
} from "./lib/profiling.js";
import { authorizeReferenceRoot } from "./reference-roots.js";

const PROFILING_ACTIONS = new Set([
  "get_overview",
  "get_module_breakdown",
  "get_hot_ops",
  "search_ops",
  "compare_chunks",
  "list_cards",
  "get_comm",
  "compare_cards",
  "compare_card_chunks",
  "get_op_instances",
  "align_op",
  "get_host_apis",
  "search_host_apis",
  "compare_host_apis",
]);

function normalizeMembers(members) {
  const source = members && typeof members === "object" ? members : {};
  const scheduler = source.scheduler && typeof source.scheduler === "object" ? source.scheduler : {};
  return {
    profiling: source.profiling || null,
    scheduler: {
      log: scheduler.log || null,
      plot: scheduler.plot || null,
      stats: scheduler.stats || null,
      logP: scheduler.logP || null,
      logD: scheduler.logD || null,
      pdMode: scheduler.pdMode || null,
    },
    host: source.host || null,
    env: source.env || null,
    ibmc: source.ibmc || null,
  };
}

function derivedMembers(group) {
  const mounts = group.mounts || {};
  return normalizeMembers({
    profiling: mounts.profiling,
    scheduler: {
      log: mounts.log,
      plot: mounts.plot,
      stats: mounts.stats,
      logP: mounts.logP,
      logD: mounts.logD,
    },
    host: mounts.host,
  });
}

function recordFromGroup(group, manifest) {
  const state = manifest?.clientState && typeof manifest.clientState === "object"
    ? manifest.clientState
    : {};
  return {
    id: group.group,
    name: group.name || group.group,
    createdAt: Number.isFinite(Number(state.createdAt)) ? Number(state.createdAt) : undefined,
    archived: Boolean(group.archived),
    members: derivedMembers(group),
  };
}

async function manifestFor(groupId) {
  try {
    return (await loadGroup(groupId, true)).manifest;
  } catch {
    return null;
  }
}

async function groupListPayload(workbench) {
  const groups = (workbench.groups || []).filter(item => !item.archived);
  const records = await Promise.all(groups.map(async item => recordFromGroup(item, await manifestFor(item.group))));
  return {
    ok: true,
    active: workbench.active || null,
    items: groups.map(item => ({ id: item.group, name: item.name || item.group })),
    records,
  };
}

async function runWorkbenchTool(name, args) {
  const outcome = await callTool(name, args);
  if (outcome.isError) {
    const error = new Error(outcome.result?.error?.message || "本地数据组操作失败");
    error.code = outcome.result?.error?.code || "local_group_error";
    throw error;
  }
  return outcome.result;
}

function newGroupId() {
  return "g" + Date.now().toString(36) + crypto.randomBytes(3).toString("hex");
}

async function readJsonBody(readBody, req) {
  const raw = await readBody(req, 32 * 1024);
  if (!raw.length) return {};
  const value = JSON.parse(raw.toString("utf8"));
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("请求体必须是对象");
  return value;
}

async function updateClientState(groupId, patch) {
  const loaded = await loadGroup(groupId, true);
  loaded.manifest.clientState = {
    ...(loaded.manifest.clientState && typeof loaded.manifest.clientState === "object"
      ? loaded.manifest.clientState
      : {}),
    ...patch,
  };
  const temporary = path.join(loaded.dir, ".pae-group-" + crypto.randomUUID() + ".tmp");
  await fsp.writeFile(temporary, JSON.stringify(loaded.manifest, null, 2), { mode: 0o600 });
  await fsp.rename(temporary, path.join(loaded.dir, "pae-group.json"));
}

async function groupRecord(id, workbench) {
  const found = (workbench.groups || []).find(item => item.group === id);
  if (!found) return null;
  return recordFromGroup(found, await manifestFor(id));
}

async function profilingState(id) {
  const loaded = await loadGroup(id);
  if (!loaded.manifest?.profiling) throw new Error("该数据组未挂载 Profiling");
  const store = await getProfilingStore(loaded);
  const overview = store.snapshot.overview;
  return {
    ok: true,
    source: loaded.manifest.profiling.mode === "reference" ? "reference" : "stored",
    source_version: store.source_version,
    overview,
    cards: overview.cards || [],
    snapshot: store.snapshot,
  };
}

export async function localGroupRequest(req, res, url, { sendJson, readBody, pickDirectory }) {
  const route = url.pathname.slice("/local-api/groups".length);
  try {
    if ((route === "" || route === "/") && req.method === "GET") {
      return sendJson(res, 200, await groupListPayload(await runWorkbenchTool("get_workbench", {})));
    }
    if ((route === "" || route === "/") && req.method === "POST") {
      const body = await readJsonBody(readBody, req);
      const group = String(body.id || newGroupId());
      await runWorkbenchTool("manage_workbench", {
        action: "create",
        group,
        name: String(body.name || "").trim() || group,
      });
      await updateClientState(group, {
        createdAt: Number(body.createdAt) || Date.now(),
      });
      const workbench = await runWorkbenchTool("get_workbench", {});
      return sendJson(res, 200, { ok: true, group: await groupRecord(group, workbench) });
    }
    const parts = route.split("/").filter(Boolean);
    const id = parts[0];
    if (!id) return sendJson(res, 404, { ok: false, message: "数据组地址无效" });
    if (parts.length === 1 && req.method === "GET") {
      const workbench = await runWorkbenchTool("get_workbench", {});
      const record = await groupRecord(id, workbench);
      if (!record) return sendJson(res, 404, { ok: false, message: "数据组不存在" });
      return sendJson(res, 200, { ok: true, active: workbench.active === id, group: record });
    }
    if (parts.length === 1 && req.method === "PATCH") {
      const body = await readJsonBody(readBody, req);
      if (body.name != null) {
        await runWorkbenchTool("manage_workbench", { action: "rename", group: id, name: String(body.name).trim() });
      }
      if (body.active === true) {
        await runWorkbenchTool("manage_workbench", { action: "select", group: id });
      }
      const workbench = await runWorkbenchTool("get_workbench", {});
      return sendJson(res, 200, {
        ok: true,
        active: workbench.active === id,
        group: await groupRecord(id, workbench),
      });
    }
    if (parts.length === 1 && req.method === "DELETE") {
      const workbench = await runWorkbenchTool("manage_workbench", { action: "archive", group: id });
      return sendJson(res, 200, await groupListPayload(workbench));
    }
    if (parts.length === 2 && parts[1] === "active" && req.method === "POST") {
      const workbench = await runWorkbenchTool("manage_workbench", { action: "select", group: id });
      return sendJson(res, 200, await groupListPayload(workbench));
    }
    if (parts.length === 2 && parts[1] === "members" && req.method === "PATCH") {
      await readJsonBody(readBody, req);
      const workbench = await runWorkbenchTool("get_workbench", {});
      return sendJson(res, 200, { ok: true, group: await groupRecord(id, workbench) });
    }
    if (parts.length === 2 && parts[1] === "select-reference" && req.method === "POST") {
      const body = await readJsonBody(readBody, req);
      const slot = String(body.slot || "profiling");
      if (slot !== "profiling") throw new Error("目前只支持直接选择 Profiling 目录");
      if (typeof pickDirectory !== "function") throw new Error("当前环境不支持系统目录选择器");
      const selected = await pickDirectory();
      if (!selected) {
        const workbench = await runWorkbenchTool("get_workbench", {});
        return sendJson(res, 200, { ok: true, cancelled: true, ...(await groupListPayload(workbench)) });
      }
      const root = await authorizeReferenceRoot(selected);
      const workbench = await runWorkbenchTool("manage_workbench", {
        action: "reference",
        group: id,
        slot,
        root_id: root.id,
        path: ".",
        name: root.name,
      });
      return sendJson(res, 200, {
        ...(await groupListPayload(workbench)),
        selected_root: { id: root.id, name: root.name },
      });
    }
    if (parts.length === 3 && parts[1] === "profiling" && parts[2] === "state" && req.method === "GET") {
      return sendJson(res, 200, await profilingState(id));
    }
    if (parts.length === 3 && parts[1] === "profiling" && parts[2] === "store" && req.method === "GET") {
      const loaded = await loadGroup(id);
      const includeSnapshot = url.searchParams.get("snapshot") !== "0";
      return sendJson(res, 200, { ok: true, ...(await getProfilingStore(loaded, { includeSnapshot })) });
    }
    if (parts.length === 4 && parts[1] === "profiling" && parts[2] === "segment" && req.method === "GET") {
      const loaded = await loadGroup(id);
      const key = decodeURIComponent(parts[3]);
      const payload = await getProfilingSegmentPayload(loaded, key, {
        full: url.searchParams.get("full") === "1",
      });
      return sendJson(res, 200, {
        ok: true,
        key,
        ...payload,
      });
    }
    if (parts.length === 5 && parts[1] === "profiling" && parts[2] === "segment" &&
        parts[4] === "page" && req.method === "POST") {
      const loaded = await loadGroup(id);
      const key = decodeURIComponent(parts[3]);
      const body = await readJsonBody(readBody, req);
      const page = await getProfilingSegmentPage(loaded, key, body);
      if (body.source_version && body.source_version !== page.source_version) {
        throw new Error("Profiling 源数据已变化，请重新加载");
      }
      return sendJson(res, 200, { ok: true, key, ...page });
    }
    if (parts.length === 5 && parts[1] === "profiling" && parts[2] === "segment" &&
        parts[4] === "aggregate" && req.method === "POST") {
      const loaded = await loadGroup(id);
      const key = decodeURIComponent(parts[3]);
      const body = await readJsonBody(readBody, req);
      const aggregate = await getProfilingSegmentAggregate(loaded, key, body);
      if (body.source_version && body.source_version !== aggregate.source_version) {
        throw new Error("Profiling 源数据已变化，请重新加载");
      }
      return sendJson(res, 200, { ok: true, key, ...aggregate });
    }
    if (parts.length === 3 && parts[1] === "profiling" && parts[2] === "query" && req.method === "POST") {
      const body = await readJsonBody(readBody, req);
      const action = String(body.action || "");
      if (!PROFILING_ACTIONS.has(action)) throw new Error("不支持的 Profiling 查询");
      const args = body.args && typeof body.args === "object" && !Array.isArray(body.args) ? body.args : {};
      const outcome = await callTool(action, { ...args, group: id });
      if (outcome.isError) throw new Error(outcome.result?.error?.message || "Profiling 查询失败");
      return sendJson(res, 200, { ok: true, result: outcome.result });
    }
    if (parts.length === 2 && parts[1] === "upload" && req.method === "POST") {
      const uploadUrl = new URL("http://localhost/workbench/upload");
      uploadUrl.searchParams.set("group", id);
      for (const key of ["slot", "name", "folder", "add"]) {
        if (url.searchParams.has(key)) uploadUrl.searchParams.set(key, url.searchParams.get(key));
      }
      const result = await upload(req, uploadUrl, readBody);
      return sendJson(res, 200, { ...result, group: await groupRecord(id, result) });
    }
    if (parts.length === 2 && (parts[1] === "mount" || parts[1] === "reference") && req.method === "POST") {
      const body = await readJsonBody(readBody, req);
      const workbench = await runWorkbenchTool("manage_workbench", {
        action: parts[1] === "reference" ? "reference" : "mount",
        group: id,
        slot: body.slot,
        path: body.path,
        ...(body.root_id ? { root_id: body.root_id } : {}),
      });
      return sendJson(res, 200, await groupListPayload(workbench));
    }
    if (parts.length === 3 && parts[1] === "mount" && req.method === "DELETE") {
      const workbench = await runWorkbenchTool("manage_workbench", { action: "unmount", group: id, slot: parts[2] });
      return sendJson(res, 200, await groupListPayload(workbench));
    }
    return sendJson(res, 404, { ok: false, message: "数据组操作不存在" });
  } catch (error) {
    return sendJson(res, 400, { ok: false, message: error.message || "数据组操作失败" });
  }
}
