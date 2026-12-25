import { ToolError } from "../errors.js";
import { cleanPageState, workbenchPages } from "./workbench-context-fields.js";

const tabIdPattern = /^[a-f0-9]{32}$/;
const groupPattern = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const visibleExpireMs = 15_000;
// 隐藏标签页的定时器会被浏览器降到约每分钟一次。
const backgroundExpireMs = 120_000;
const applyWaitMinMs = 50;
const applyWaitMaxMs = 15_000;
const tabs = new Map();
const pendingApplies = new Map();
let activationOrder = 0;
let applyOrder = 0;

function prune(now) {
  for (const [id, tab] of tabs) {
    const expireMs = tab.visible || tab.closed ? visibleExpireMs : backgroundExpireMs;
    if (now - tab.updatedAt >= expireMs) tabs.delete(id);
  }
}

function validateSnapshot(snapshot) {
  if (typeof snapshot?.tab_id !== "string" || !tabIdPattern.test(snapshot.tab_id) ||
      !Number.isSafeInteger(snapshot.sequence) || snapshot.sequence < 1) {
    throw new ToolError("invalid_argument", "工作台上下文缺少有效的标签页标识或序号");
  }
  if (snapshot.applied !== undefined && (typeof snapshot.applied !== "object" || snapshot.applied === null ||
      typeof snapshot.applied.id !== "string" || typeof snapshot.applied.ok !== "boolean")) {
    throw new ToolError("invalid_argument", "工作台应用回执不合法");
  }
  if (snapshot.closed === true) return;
  if (typeof snapshot.page !== "string" || !Object.hasOwn(workbenchPages, snapshot.page) ||
      (snapshot.group != null && (typeof snapshot.group !== "string" || !groupPattern.test(snapshot.group)))) {
    throw new ToolError("invalid_argument", "工作台上下文的页面或数据组不合法");
  }
}

function settleApply(record, outcome) {
  if (!record || record.settled) return;
  record.settled = true;
  clearTimeout(record.timer);
  record.resolve(outcome);
}

function failPending(tab, outcome) {
  const record = pendingApplies.get(tab);
  if (!record) return;
  pendingApplies.delete(tab);
  settleApply(record, outcome);
}

export function updateWorkbenchContext(snapshot) {
  validateSnapshot(snapshot);
  const now = Date.now();
  prune(now);
  const old = tabs.get(snapshot.tab_id);
  if (old && old.sequence >= snapshot.sequence) return { ok: true, accepted: false };
  if (snapshot.closed === true) {
    failPending(snapshot.tab_id, { ok: false, status: "workbench_closed", code: "workbench_closed",
      message: "工作台页面在应用前已关闭" });
  }

  const closed = snapshot.closed === true;
  const page = closed ? null : { id: snapshot.page, title: workbenchPages[snapshot.page] };
  const rank = !old || snapshot.activate === true ? ++activationOrder : old.rank;
  tabs.delete(snapshot.tab_id);
  if (tabs.size >= 64) tabs.delete(tabs.keys().next().value);
  tabs.set(snapshot.tab_id, {
    tab_id: snapshot.tab_id, sequence: snapshot.sequence, updatedAt: now, closed, rank, page,
    visible: !closed && snapshot.visible === true, group: closed ? null : snapshot.group ?? null,
    page_state: closed ? null : cleanPageState(snapshot.page, snapshot.page_state),
  });

  const response = { ok: true, accepted: true };
  if (closed) return response;

  const record = pendingApplies.get(snapshot.tab_id);
  if (!record) return response;
  if (snapshot.applied && snapshot.applied.id === record.id) {
    pendingApplies.delete(snapshot.tab_id);
    const state = tabs.get(snapshot.tab_id);
    settleApply(record, snapshot.applied.ok
      ? { ok: true, status: "applied", id: record.id, page: record.page, params: record.params,
        tab_id: snapshot.tab_id, group: state.group, page_state: state.page_state }
      : { ok: false, status: "rejected", code: "apply_failed", id: record.id,
        message: String(snapshot.applied.error || "工作台页面未能应用参数").slice(0, 200) });
    return response;
  }
  if (snapshot.page !== record.page) {
    failPending(snapshot.tab_id, { ok: false, status: "rejected", code: "page_not_ready",
      message: `工作台已离开「${workbenchPages[record.page]}」页，未应用参数` });
    return response;
  }
  response.apply = { id: record.id, page: record.page, params: record.params };
  return response;
}

export function getWorkbenchContext({ tab_id } = {}) {
  prune(Date.now());
  const ordered = [...tabs.values()].filter(tab => !tab.closed)
    .sort((a, b) => Number(b.visible) - Number(a.visible) || b.rank - a.rank);
  const chosen = tab_id ? ordered.find(tab => tab.tab_id === tab_id) : ordered[0];
  const choices = ordered.map(({ tab_id, page, group, visible }) => ({ tab_id, page, group, visible }));
  if (!chosen) return { ok: true, status: "unavailable", source: "workbench", tabs: choices };
  const { page, page_state, group, visible, updatedAt } = chosen;
  return {
    ok: true, status: visible ? "live" : "background", source: "workbench",
    tab_id: chosen.tab_id, page, group, page_state, updated_at: new Date(updatedAt).toISOString(),
    age_ms: Math.max(0, Date.now() - updatedAt), stale: false, tabs: choices,
  };
}

export function workbenchAnalysisSnapshot(page, { allowBackground = false, expectedGroup } = {}) {
  const current = getWorkbenchContext();
  const readable = current.status === "live"
    || (allowBackground && current.status === "background");
  if (!readable || current.page.id !== page) return null;
  if (expectedGroup != null && current.group !== expectedGroup) return null;
  const { ready, params = {}, result } = current.page_state;
  return {
    ok: true, group: current.group, ready, params, result,
    source: current.source, status: current.status, tab_id: current.tab_id,
    updated_at: current.updated_at, age_ms: current.age_ms, stale: current.stale,
  };
}

/** 免配对写入：把参数交给当前工作台标签页，页面下次同步上下文时取走并回执。 */
export function requestWorkbenchApply({ page, params, tab_id, expectedGroupId, waitMs }) {
  const current = getWorkbenchContext(tab_id ? { tab_id } : {});
  if (current.status === "unavailable") {
    throw new ToolError("workbench_not_open", "没有打开的工作台页面；请先在浏览器打开 /workbench 并切到对应分析页");
  }
  if (current.page?.id !== page) {
    throw new ToolError("page_not_ready",
      `工作台当前在「${current.page?.title || "未知"}」页，不在「${workbenchPages[page]}」页；请先切换页面`,
      { current_page: current.page?.id || null, expected_page: page });
  }
  if (current.status !== "live") {
    throw new ToolError("workbench_background",
      `工作台「${workbenchPages[page]}」页当前在后台；请先切回该页面后再正式应用参数`,
      { current_page: current.page?.id || null, status: current.status });
  }
  if (expectedGroupId && current.group && expectedGroupId !== current.group) {
    throw new ToolError("group_mismatch", "工作台当前数据组已切换，拒绝把旧请求应用到新数据组",
      { current_group_id: current.group, expected_group_id: expectedGroupId });
  }
  const id = `apply-${++applyOrder}`;
  const wait = Math.max(applyWaitMinMs, Math.min(Number(waitMs) || 5000, applyWaitMaxMs));
  return new Promise(resolve => {
    failPending(current.tab_id, { ok: false, status: "superseded", code: "superseded", id: null,
      message: "已被新的应用请求取代" });
    const record = { id, page, params, resolve, settled: false, timer: null };
    pendingApplies.set(current.tab_id, record);
    record.timer = setTimeout(() => {
      if (pendingApplies.get(current.tab_id) !== record) return;
      pendingApplies.delete(current.tab_id);
      settleApply(record, { ok: false, status: "timeout", code: "timeout", id,
        message: "工作台页面未在等待时间内回执；请确认页面已打开且未休眠后重试" });
    }, wait);
  });
}
