import test from "node:test";
import { fixtureOptions } from "./fixture-options.mjs";
import assert from "node:assert/strict";
import http from "node:http";
import fsp from "node:fs/promises";
import path from "node:path";
import { connectServer, callTool } from "./helpers.mjs";
import {
  addMultiCardProfilingDir, addProfilingZip, addWebLinkCsvGroup, makeTempRoot, removeTempRoot,
} from "./fixtures.mjs";

function jsonResponse(res, status, payload) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(payload));
}

function errorResponse(res, status, code, message, details) {
  const error = { code, message };
  if (details !== undefined) error.details = details;
  jsonResponse(res, status, { ok: false, error });
}

async function readJson(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

async function startRelay() {
  const relay = {
    sessionId: "wl-test-session",
    pairCode: "ABCD-EFGH",
    agentToken: "agent-secret-token-should-not-leak",
    browserToken: "browser-secret-token-should-not-leak",
    paired: false,
    browserConnected: true,
    selectionVersion: 5,
    context: {
      group_id: "web-group-1",
      group_name: "网页组一",
      ready: true,
      dataset_id: "dataset-one",
      selection: { kind: "file" },
      page: { id: "workload-analysis", title: "AI负载分析", route: "#workload-analysis" },
      page_state: {
        ready: true,
        dataset_id: "dataset-one",
        selection: { kind: "pass", passIdx: 0, chunkK: 1 },
        raw_trace: "SECRET",
      },
      recent_actions: [
        { kind: "navigate", at: 1700000000000, page_id: "workload-analysis", title: "AI负载分析", summary: "切换到 AI负载分析" },
        { kind: "bogus", at: 1700000000000, page_id: "workload-analysis", summary: "忽略" },
      ],
    },
    bindings: {},
    commandOutcome: { status: "done", result: { ok: true } },
    lastLocate: null,
    requests: [],
    commandSeq: 0,
  };

  const stateView = () => {
    const groupId = relay.context && relay.context.group_id ? relay.context.group_id : null;
    const binding = groupId ? relay.bindings[groupId] || null : null;
    return {
      session_id: relay.sessionId,
      paired: relay.paired,
      status: relay.paired
        ? (relay.browserConnected ? "connected" : "browser_disconnected")
        : "not_paired",
      agent_name: "pae-mcp",
      browser_connected: relay.browserConnected,
      selection_version: relay.selectionVersion,
      context: relay.context,
      web_group_id: groupId,
      binding,
      bindings: Object.values(relay.bindings),
      pair_expires_at: Math.floor(Date.now() / 1000) + 600,
    };
  };

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const body = req.method === "POST" ? await readJson(req) : null;
    relay.requests.push({ method: req.method, path: url.pathname, body });
    if (req.method === "POST" && url.pathname === "/api/v1/web-link/claim") {
      if (!relay.pairCode || body.code !== relay.pairCode) {
        errorResponse(res, 404, "pair_code_invalid", "配对码不存在或已失效，请在网页重新获取");
        return;
      }
      relay.paired = true;
      relay.pairCode = null;
      jsonResponse(res, 200, {
        ok: true,
        session_id: relay.sessionId,
        agent_token: relay.agentToken,
        agent_name: "pae-mcp",
        selection_version: relay.selectionVersion,
        status: relay.browserConnected ? "connected" : "browser_disconnected",
      });
      return;
    }
    const token = req.headers["x-pae-link-token"];
    if (token !== relay.agentToken) {
      errorResponse(res, 401, "unauthorized", "会话令牌无效或与当前角色不匹配");
      return;
    }
    if (req.method === "GET" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/state`) {
      jsonResponse(res, 200, { ok: true, ...stateView() });
      return;
    }
    if (req.method === "POST" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/bind`) {
      const currentGroup = stateView().web_group_id;
      const requested = body.web_group_id || currentGroup;
      if (!currentGroup || requested !== currentGroup) {
        errorResponse(res, 409, "group_mismatch", "只能绑定网页当前显示的数据组；请先在网页切到目标组后再绑定", {
          current_group_id: currentGroup, requested_group_id: requested,
        });
        return;
      }
      const binding = { web_group_id: requested, local_group: body.local_group, bound_at: 1 };
      relay.bindings[requested] = binding;
      jsonResponse(res, 200, { ok: true, binding, bindings: Object.values(relay.bindings) });
      return;
    }
    if (req.method === "POST" && url.pathname === `/api/v1/web-link/sessions/${relay.sessionId}/locate`) {
      if (body.expected_version !== relay.selectionVersion) {
        errorResponse(res, 409, "stale_selection", "网页当前选择已经变化，请读取最新上下文后重试", {
          current_version: relay.selectionVersion,
        });
        return;
      }
      if (!relay.browserConnected) {
        errorResponse(res, 409, "web_disconnected", "网页已断开轮询，请刷新或重新打开网页后重试");
        return;
      }
      relay.commandSeq += 1;
      relay.lastLocate = body;
      relay.command = {
        request_id: `req-test-${relay.commandSeq}`,
        expected_version: body.expected_version,
        target: body.target,
        status: "pending",
        result: null,
        created_at: 1,
        expires_at: 31,
      };
      jsonResponse(res, 200, {
        ok: true,
        request_id: relay.command.request_id,
        status: "pending",
        expected_version: body.expected_version,
        web_group_id: stateView().web_group_id,
        expires_at: 31,
      });
      return;
    }
    if (req.method === "GET" && url.pathname.startsWith(`/api/v1/web-link/sessions/${relay.sessionId}/commands/`)) {
      if (!relay.command) {
        errorResponse(res, 404, "command_not_found", "定位请求不存在或已清理");
        return;
      }
      const command = { ...relay.command };
      if (command.status === "pending" && relay.commandOutcome.status === "done") {
        command.status = "done";
        command.result = relay.commandOutcome.result;
        command.acked_at = 2;
        relay.command = command;
      }
      jsonResponse(res, 200, { ok: true, ...command });
      return;
    }
    errorResponse(res, 404, "not_found", "测试中继没有这个路由");
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  return {
    relay,
    url: `http://127.0.0.1:${address.port}`,
    async close() {
      await new Promise((resolve) => {
        server.close(resolve);
        server.closeAllConnections?.();
      });
    },
  };
}

function webSetup(root, relay, extra = {}) {
  return {
    env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_WEB_URL: relay?.url ?? "", ...extra },
    pairCode: relay?.relay.pairCode,
  };
}

async function ensureProfilingGroups({ realProfiling = false } = {}) {
  const root = await makeTempRoot();
  if (realProfiling) {
    await addProfilingZip(root, "single");
    await addMultiCardProfilingDir(root, "multi");
  } else {
    await addWebLinkCsvGroup(root, "single", "whole");
    await addWebLinkCsvGroup(root, "multi", "run");
  }
  return root;
}

async function writeRootMarker(root, rootId, name = "测试根") {
  await fsp.writeFile(
    path.join(root, ".pae-mcp-root.json"),
    JSON.stringify({ version: 1, root_id: rootId, name }),
    "utf8",
  );
}

function autoContext(groupId, rootId, overrides = {}) {
  return {
    group_id: groupId,
    group_name: "自动联动组",
    ready: true,
    dataset_id: "dataset-auto",
    card: { index: 0, label: "whole", rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 } },
    selection: { kind: "file" },
    mcp: {
      status: "ready",
      registered: true,
      local_group: groupId,
      root_id: rootId,
      root_name: "测试根",
    },
    ...overrides,
  };
}

test("工作台自动登记的组在同一数据根下可直接按绑定查询，无需手改清单", async () => {
  const root = await makeTempRoot();
  await writeRootMarker(root, "root-auto");
  await addWebLinkCsvGroup(root, "gweb1", "whole", { web_group_id: "gweb1", name: "自动组" });
  const relay = await startRelay();
  relay.relay.context = autoContext("gweb1", "root-auto");
  relay.relay.bindings.gweb1 = {
    web_group_id: "gweb1", local_group: "gweb1", bound_at: 1, source: "auto", root_id: "root-auto",
  };
  const { client, transport } = await connectServer(webSetup(root, relay));
  try {
    const context = await callTool(client, "get_web_context", {});
    assert.equal(context.result.isError, undefined, context.text);
    assert.equal(context.data.context.mcp.status, "ready");
    assert.equal(context.data.context.mcp.root_id, "root-auto");
    assert.equal(context.data.binding.source, "auto");
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.group, "gweb1");
    assert.equal(overview.data.defaultCard.key, "whole");
    const listed = await callTool(client, "list_data_groups", {});
    assert.equal(listed.result.isError, undefined, listed.text);
    assert.equal(listed.data.root_id, "root-auto");
    assert.equal(listed.data.root_name, "测试根");
    assert.equal(listed.data.groups[0].web_group_id, "gweb1");
    const claim = relay.relay.requests.find(({ path: url }) => url === "/api/v1/web-link/claim");
    assert.equal(claim?.body.root_id, "root-auto");
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("自动绑定校验根 ID、清单组 ID 与本地组存在性，失败给出可操作错误", async () => {
  const root = await makeTempRoot();
  await writeRootMarker(root, "root-1");
  await addWebLinkCsvGroup(root, "gweb1", "whole", { web_group_id: "gweb1" });
  const relay = await startRelay();
  const binding = {
    web_group_id: "gweb1", local_group: "gweb1", bound_at: 1, source: "auto", root_id: "root-1",
  };
  relay.relay.bindings.gweb1 = binding;
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "gweb1" }));
  try {
    relay.relay.context = autoContext("gweb1", "root-2");
    const wrongRoot = await callTool(client, "get_overview", {});
    assert.equal(wrongRoot.result.isError, true, wrongRoot.text);
    assert.equal(wrongRoot.data.error.code, "web_root_mismatch");
    assert.match(wrongRoot.data.error.message, /数据根/);
    const explicit = await callTool(client, "get_overview", { group: "gweb1" });
    assert.equal(explicit.result.isError, undefined, explicit.text);

    relay.relay.context = autoContext("gweb1", "root-1");
    await fsp.writeFile(
      path.join(root, "gweb1", "pae-group.json"),
      JSON.stringify({
        name: "组", web_group_id: "gother",
        profiling: { path: "profiling", name: "fixture-profiling" },
      }),
      "utf8",
    );
    const wrongGroup = await callTool(client, "get_overview", {});
    assert.equal(wrongGroup.result.isError, true, wrongGroup.text);
    assert.equal(wrongGroup.data.error.code, "web_group_mismatch");
    assert.match(wrongGroup.data.error.message, /工作台/);

    relay.relay.context = autoContext("gmissing", "root-1");
    relay.relay.bindings.gmissing = {
      web_group_id: "gmissing", local_group: "gmissing", bound_at: 1, source: "auto", root_id: "root-1",
    };
    const missing = await callTool(client, "get_hot_ops", { topN: 1 });
    assert.equal(missing.result.isError, true, missing.text);
    assert.equal(missing.data.error.code, "web_group_missing");
    assert.match(missing.data.error.message, /网页/);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("手动绑定时清单记录了其他网页组 ID 也拒绝，避免同名组串数据", async () => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "gweb1", "whole", { web_group_id: "gother" });
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "gweb1" }));
  try {
    const mismatch = await callTool(client, "bind_web_group", { group: "gweb1" });
    assert.equal(mismatch.result.isError, true, mismatch.text);
    assert.equal(mismatch.data.error.code, "web_group_mismatch");
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("未配置网页联动时 get_web_context 返回未配置状态，分析工具仍按本地组工作", async () => {
  const root = await ensureProfilingGroups();
  const { client, transport } = await connectServer({
    env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "single" },
  });
  try {
    const context = await callTool(client, "get_web_context", {});
    assert.equal(context.result.isError, undefined, context.text);
    assert.equal(context.data.configured, false);
    assert.equal(context.data.paired, false);
    assert.equal(context.data.status, "not_configured");
    assert.match(context.data.hint, /PAE_MCP_WEB_URL/);
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.group, "single");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});

test("配对码换取会话后读取上下文，不回传任何令牌", async () => {
  const root = await ensureProfilingGroups();
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "single" }));
  try {
    const context = await callTool(client, "get_web_context", {});
    assert.equal(context.result.isError, undefined, context.text);
    assert.equal(context.data.configured, true);
    assert.equal(context.data.paired, true);
    assert.equal(context.data.status, "connected");
    assert.equal(context.data.session_id, relay.relay.sessionId);
    assert.equal(context.data.context.group_name, "网页组一");
    assert.deepEqual(context.data.context.page, {
      id: "workload-analysis",
      title: "AI负载分析",
      route: "#workload-analysis",
    });
    assert.deepEqual(context.data.context.page_state.selection, { kind: "pass", passIdx: 0, chunkK: 1 });
    assert.equal("raw_trace" in context.data.context.page_state, false);
    assert.equal(context.data.context.recent_actions.length, 1);
    assert.equal(context.data.context.recent_actions[0].kind, "navigate");
    assert.equal(context.data.context.selection.kind, "file");
    assert.equal(context.data.binding, null);
    assert.equal(context.text.includes(relay.relay.agentToken), false);
    assert.equal(context.text.includes(relay.relay.browserToken), false);
    assert.equal(relay.relay.paired, true);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("get_web_context 校验并透传参数动作的白名单前后值", async () => {
  const root = await ensureProfilingGroups();
  const relay = await startRelay();
  relay.relay.context.recent_actions = [
    {
      kind: "navigate",
      at: 1700000000000,
      page_id: "home",
      title: "伪造标题",
      summary: "切换页面",
      changes: [{ key: "mnbt", before: 1, after: 2 }],
    },
    {
      kind: "scheduler_params",
      at: 1700000000001,
      page_id: "vllm-scheduler",
      title: "伪造标题",
      summary: "修改调度参数",
      changes: [
        { key: "mnbt", before: 4096, after: 8192, secret: "SECRET" },
        { key: "chunked", before: false, after: true },
        { key: "p_parallel.tp", before: 1, after: 2 },
        { key: "policy", before: "fcfs", after: "srf" },
        { key: "mml", before: 8192, after: 4096 },
        { key: "mns", before: 1, after: 2 },
      ],
    },
    {
      kind: "memory_params",
      at: 1700000000002,
      page_id: "kv-calculator",
      title: "显存计算",
      summary: "修改显存参数",
      changes: [
        { key: "input_len", before: 2048, after: 4096 },
        { key: "evil", before: "SECRET", after: "SECRET" },
        { key: "model", before: { nested: 1 }, after: 2 },
        { key: "input_len", before: null, after: 2048 },
      ],
    },
  ];
  const { client, transport } = await connectServer(webSetup(root, relay));
  try {
    const context = await callTool(client, "get_web_context", {});
    assert.equal(context.result.isError, undefined, context.text);
    const actions = context.data.context.recent_actions;
    assert.equal(actions.length, 3);
    assert.equal("changes" in actions[0], false);
    assert.deepEqual(actions[1].changes, [
      { key: "mnbt", before: 4096, after: 8192 },
      { key: "chunked", before: false, after: true },
      { key: "p_parallel.tp", before: 1, after: 2 },
      { key: "policy", before: "fcfs", after: "srf" },
      { key: "mml", before: 8192, after: 4096 },
    ]);
    assert.equal(actions[1].changes.some((change) => "secret" in change), false);
    assert.deepEqual(actions[2].changes, [
      { key: "input_len", before: 2048, after: 4096 },
      { key: "input_len", before: null, after: 2048 },
    ]);
    assert.equal(context.text.includes("SECRET"), false);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("显式绑定本地组后，分析工具默认采用网页当前卡与 chunk 选择，显式参数优先", fixtureOptions.profiling, async () => {
  const root = await ensureProfilingGroups({ realProfiling: true });
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay));
  try {
    const bound = await callTool(client, "bind_web_group", { group: "single" });
    assert.equal(bound.result.isError, undefined, bound.text);
    assert.equal(bound.data.binding.local_group, "single");
    assert.equal(bound.data.binding.web_group_id, "web-group-1");

    relay.relay.context = {
      group_id: "web-group-1",
      group_name: "网页组一",
      ready: true,
      dataset_id: "dataset-one",
      card: { index: 0, label: "whole", rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 } },
      selection: { kind: "pass", passIdx: 0 },
      selection_label: "chunk 1",
    };
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.group, "single");
    assert.equal(overview.data.defaultCard.key, "whole");

    const hot = await callTool(client, "get_hot_ops", { topN: 3 });
    assert.equal(hot.result.isError, undefined, hot.text);
    assert.equal(hot.data.nRows, 996);

    const breakdown = await callTool(client, "get_module_breakdown", {});
    assert.equal(breakdown.result.isError, undefined, breakdown.text);
    assert.equal(breakdown.data.chunkK, 1);

    const explicit = await callTool(client, "get_module_breakdown", { chunkK: 2 });
    assert.equal(explicit.result.isError, undefined, explicit.text);
    assert.equal(explicit.data.chunkK, 2);

    const explicitGroup = await callTool(client, "get_hot_ops", { group: "multi", topN: 1 });
    assert.equal(explicitGroup.result.isError, undefined, explicitGroup.text);
    assert.equal(explicitGroup.data.group, "multi");
    assert.equal(explicitGroup.data.nRows, 29916);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("多卡组按网页卡 rank 映射到本地卡，显式 card 覆盖默认", fixtureOptions.profiling, async () => {
  const root = await ensureProfilingGroups({ realProfiling: true });
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "single" }));
  try {
    const cards = await callTool(client, "list_cards", { group: "multi" });
    assert.equal(cards.result.isError, undefined, cards.text);
    const second = cards.data.cards[1];
    assert.equal(second.rn, 1);
    await callTool(client, "bind_web_group", { group: "multi" });
    relay.relay.context = {
      group_id: "web-group-1",
      group_name: "网页组一",
      ready: true,
      dataset_id: "dataset-multi",
      card: {
        index: 1, label: second.label,
        rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: second.ep, rn: second.rn },
      },
      selection: { kind: "file" },
    };
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.group, "multi");
    assert.equal(overview.data.defaultCard.key, second.key);
    const explicit = await callTool(client, "get_host_apis", { card: cards.data.cards[0].key, topN: 2 });
    assert.equal(explicit.result.isError, undefined, explicit.text);
    assert.equal(explicit.data.cardKey, cards.data.cards[0].key);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("网页切到未绑定组时拒绝默认注入并给出绑定提示，显式组仍可按本地数据查询", async () => {
  const root = await ensureProfilingGroups();
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "single" }));
  try {
    await callTool(client, "bind_web_group", { group: "single" });
    relay.relay.context = {
      group_id: "web-group-2",
      group_name: "网页组二",
      ready: true,
      dataset_id: "dataset-two",
      selection: { kind: "file" },
    };
    const denied = await callTool(client, "get_hot_ops", { topN: 1 });
    assert.equal(denied.result.isError, true);
    assert.equal(denied.data.error.code, "web_group_unbound");
    assert.match(denied.data.error.message, /bind_web_group/);
    assert.match(denied.data.error.message, /group/);
    const explicit = await callTool(client, "get_hot_ops", { group: "single", topN: 1 });
    assert.equal(explicit.result.isError, undefined, explicit.text);
    assert.ok(explicit.data.nRows > 0);
    const rebind = await callTool(client, "bind_web_group", { group: "single" });
    assert.equal(rebind.result.isError, undefined, rebind.text);
    assert.equal(rebind.data.binding.web_group_id, "web-group-2");
    const mismatch = await callTool(client, "bind_web_group", { group: "single", web_group_id: "web-group-1" });
    assert.equal(mismatch.result.isError, true);
    assert.equal(mismatch.data.error.code, "group_mismatch");
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("定位成功回执、旧版本拒绝、网页拒绝与超时分别返回明确状态", async () => {
  const root = await ensureProfilingGroups();
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay));
  try {
    await callTool(client, "bind_web_group", { group: "single" });
    relay.relay.context = {
      group_id: "web-group-1",
      group_name: "网页组一",
      ready: true,
      dataset_id: "dataset-one",
      card: { index: 0, label: "whole", rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 } },
      selection: { kind: "file" },
    };
    const located = await callTool(client, "locate_web", {
      kind: "pass", passIdx: 1,
      card: { index: 0, label: "whole", rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 } },
      wait_ms: 1000,
    });
    assert.equal(located.result.isError, undefined, located.text);
    assert.equal(located.data.ok, true);
    assert.equal(located.data.applied, true);
    assert.equal(located.data.status, "applied");
    assert.equal(located.data.request_id, "req-test-1");
    assert.equal(relay.relay.lastLocate.expected_version, 5);
    assert.equal(relay.relay.lastLocate.target.datasetId, "dataset-one");
    assert.equal(relay.relay.lastLocate.target.kind, "pass");
    assert.equal(relay.relay.lastLocate.target.passIdx, 1);
    assert.equal(relay.relay.lastLocate.target.card.label, "whole");
    assert.equal(located.text.includes(relay.relay.agentToken), false);

    const stale = await callTool(client, "locate_web", {
      kind: "pass", passIdx: 1, expected_version: 4, wait_ms: 1000,
    });
    assert.equal(stale.result.isError, true);
    assert.equal(stale.data.error.code, "stale_selection");
    assert.equal(stale.data.error.details.current_version, 5);

    relay.relay.commandOutcome = {
      status: "done",
      result: { ok: false, code: "op_not_found", message: "当前选择范围内没有匹配该名称的算子" },
    };
    const rejected = await callTool(client, "locate_web", { kind: "op", op: "NoSuchOp", wait_ms: 1000 });
    assert.equal(rejected.result.isError, undefined, rejected.text);
    assert.equal(rejected.data.ok, false);
    assert.equal(rejected.data.applied, false);
    assert.equal(rejected.data.status, "rejected");
    assert.equal(rejected.data.code, "op_not_found");

    relay.relay.commandOutcome = { status: "pending", result: null };
    const timeout = await callTool(client, "locate_web", { kind: "file", wait_ms: 150 });
    assert.equal(timeout.result.isError, undefined, timeout.text);
    assert.equal(timeout.data.applied, false);
    assert.equal(timeout.data.status, "timeout");
    assert.match(timeout.data.message, /尚未回执|重新发起/);
  } finally {
    await transport.close();
    await relay.close();
    await removeTempRoot(root);
  }
});

test("网页断开时定位报错且分析工具回退本地默认组；平台不可达时仍可单独使用 MCP", async () => {
  const root = await ensureProfilingGroups();
  const relay = await startRelay();
  const { client, transport } = await connectServer(webSetup(root, relay, { PAE_MCP_GROUP: "single" }));
  try {
    await callTool(client, "bind_web_group", { group: "multi" });
    relay.relay.browserConnected = false;
    const context = await callTool(client, "get_web_context", {});
    assert.equal(context.result.isError, undefined, context.text);
    assert.equal(context.data.status, "browser_disconnected");
    const denied = await callTool(client, "locate_web", { kind: "file", wait_ms: 500 });
    assert.equal(denied.result.isError, true);
    assert.equal(denied.data.error.code, "web_disconnected");
    const overview = await callTool(client, "get_overview", {});
    assert.equal(overview.result.isError, undefined, overview.text);
    assert.equal(overview.data.group, "single");

    await relay.close();
    const offline = await callTool(client, "get_hot_ops", { topN: 1 });
    assert.equal(offline.result.isError, undefined, offline.text);
    assert.equal(offline.data.group, "single");
    const failed = await callTool(client, "get_web_context", {});
    assert.equal(failed.result.isError, true);
    assert.equal(failed.data.error.code, "web_unreachable");
  } finally {
    await transport.close();
    await removeTempRoot(root);
  }
});
