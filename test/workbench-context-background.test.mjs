import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";
import { getWorkbenchContext, updateWorkbenchContext } from "../src/lib/workbench-context.js";

test("隐藏标签页的后台快照可跨过浏览器一分钟定时器节流", t => {
  const originalNow = Date.now;
  t.after(() => { Date.now = originalNow; });
  let now = 2_000_000;
  Date.now = () => now;
  const tabId = "d".repeat(32);
  updateWorkbenchContext({
    tab_id: tabId, sequence: 1, page: "workbench", visible: false, activate: false,
    group: "w", page_state: { ready: true, name: "w", mounts: {} },
  });

  now += 75_000;
  const background = getWorkbenchContext({ tab_id: tabId });
  assert.equal(background.status, "background");
  assert.equal(background.page.id, "workbench");
  assert.equal(background.group, "w");

  now += 60_000;
  const expired = getWorkbenchContext({ tab_id: tabId });
  assert.equal(expired.status, "unavailable");
});

test("隐藏的独立工作台仍持续发送心跳，避免后台快照过期", async () => {
  const source = await readFile(new URL("../runtime/workbench/context.js", import.meta.url), "utf8");
  let tick = null;
  const sent = [];
  const createWorkbenchContext = runInNewContext(source + ";createWorkbenchContext", {
    crypto: { getRandomValues(bytes) { bytes.fill(1); return bytes; } },
    document: { hidden: true, hasFocus: () => false, addEventListener() {} },
    window: { addEventListener() {} },
    setInterval(callback, delay) {
      assert.equal(delay, 3000);
      tick = callback;
    },
  });
  const context = createWorkbenchContext((snapshot, closed) => sent.push({ snapshot, closed }));
  context.home({ active: "w", groups: [{ group: "w", name: "w", mounts: {} }] });
  assert.equal(sent.length, 1);
  assert.equal(sent[0].snapshot.visible, false);

  tick();
  assert.equal(sent.length, 2);
  assert.equal(sent[1].snapshot.visible, false);
  assert.equal(sent[1].snapshot.sequence, 2);
});
