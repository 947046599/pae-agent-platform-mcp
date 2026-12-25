import test from "node:test";
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import path from "node:path";
import {
  addWebLinkCsvGroup,
  makeTempRoot,
  removeTempRoot,
  writeManifest,
} from "./fixtures.mjs";
import { loadGroup } from "../src/groups.js";
import {
  getProfilingSegmentAggregate,
  getCompactProfilingState,
  getProfilingSegmentPage,
  getProfilingSegmentPayload,
  getProfilingSegment,
  getProfilingStore,
  loadProfilingApis,
} from "../src/lib/profiling.js";
import { createHttpServer } from "../src/http-server.js";

test("Profiling 桥侧数据兼容原页面且按需读取引用目录", async (t) => {
  const dataRoot = await makeTempRoot();
  const referenceRoot = await makeTempRoot();
  const donor = await addWebLinkCsvGroup(dataRoot, "donor", "whole");
  await fsp.rename(path.join(donor, "profiling"), path.join(referenceRoot, "profiling"));
  await fsp.rm(donor, { recursive: true, force: true });
  const groupDir = await writeManifest(dataRoot, "ref", {
    name: "桥接 Profiling",
    profiling: {
      mode: "reference",
      root_id: "pending",
      path: "profiling",
      name: "引用数据",
    },
  });
  const manifestPath = path.join(groupDir, "pae-group.json");
  const manifest = JSON.parse(await fsp.readFile(manifestPath, "utf8"));

  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  const previousReferences = process.env.PAE_BRIDGE_REFERENCE_ROOTS;
  process.env.PAE_MCP_DATA_ROOT = dataRoot;
  process.env.PAE_BRIDGE_REFERENCE_ROOTS = referenceRoot;
  t.after(async () => {
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    if (previousReferences === undefined) delete process.env.PAE_BRIDGE_REFERENCE_ROOTS;
    else process.env.PAE_BRIDGE_REFERENCE_ROOTS = previousReferences;
    await removeTempRoot(dataRoot);
    await removeTempRoot(referenceRoot);
  });

  const { listReferenceRoots } = await import("../src/reference-roots.js");
  const roots = await listReferenceRoots();
  manifest.profiling.root_id = roots[0].id;
  await fsp.writeFile(manifestPath, JSON.stringify(manifest, null, 2), "utf8");

  const loaded = await loadGroup("ref");
  const store = await getProfilingStore(loaded);
  assert.equal(store.record.id, "ref");
  assert.equal(store.record.name, "引用数据");
  assert.equal(store.record.form, "whole");
  assert.ok(store.record.createdAt > 0, "缺少显式创建时间时使用清单时间而不是 1970 年");
  assert.equal(store.segment_keys.length, 1);
  assert.equal(store.snapshot.overview.model, store.record.model.id);
  assert.ok(store.snapshot.hot_ops.ops.length > 0);
  assert.equal(JSON.stringify(store).includes(referenceRoot), false);
  assert.deepEqual(await fsp.readdir(groupDir), ["pae-group.json"]);

  const key = store.segment_keys[0];
  const slim = await getProfilingSegment(loaded, key, false);
  const full = await getProfilingSegment(loaded, key, true);
  assert.ok(slim && !Array.isArray(slim.rows), "首屏只需要精简结构");
  assert.ok(Array.isArray(full.rows) && full.rows.length > 0, "明细按需加载完整分段");
  assert.equal(JSON.stringify(full).includes(referenceRoot), false);

  const server = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
  });
  t.after(() => server.close());
  const storeResponse = await fetch(`http://127.0.0.1:${server.port}/local-api/groups/ref/profiling/store`);
  const storePayload = await storeResponse.json();
  assert.equal(storeResponse.status, 200);
  assert.equal(storePayload.snapshot.overview.ok, undefined);
  assert.ok(storePayload.snapshot.overview.cards.length > 0);
  const segmentResponse = await fetch(
    `http://127.0.0.1:${server.port}/local-api/groups/ref/profiling/segment/${encodeURIComponent(key)}?full=1`
  );
  const segmentPayload = await segmentResponse.json();
  assert.equal(segmentResponse.status, 200);
  assert.ok(segmentPayload.segment.rows.length > 0);
});

test("大型 Profiling 分段不返回完整 rows，并可按范围分页读取", async (t) => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "large", "whole");
  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  const previousThreshold = process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
  process.env.PAE_MCP_DATA_ROOT = root;
  delete process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
  t.after(async () => {
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    if (previousThreshold === undefined) delete process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
    else process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES = previousThreshold;
    await removeTempRoot(root);
  });

  const loaded = await loadGroup("large");
  const store = await getProfilingStore(loaded, { includeSnapshot: false });
  const key = store.segment_keys[0];
  const full = await getProfilingSegmentPayload(loaded, key, { full: true });
  assert.equal(full.mode, "full");
  const expectedRows = full.segment.rows.length - 1;

  process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES = "64";
  const descriptor = await getProfilingSegmentPayload(loaded, key, { full: true });
  assert.equal(descriptor.mode, "paged");
  assert.equal(descriptor.segment.rows, undefined, "大型首包不能携带完整 rows");
  const runtimeSlim = loadProfilingApis().parseWorker.slimSeg(full.segment);
  assert.deepEqual(descriptor.segment, runtimeSlim, "流式列投影生成的精简结构与完整解析一致");
  assert.ok(descriptor.source_bytes > 64);

  const rows = [];
  let rowStart = 0;
  let header = null;
  let pages = 0;
  let hasMore = true;
  while (hasMore) {
    const page = await getProfilingSegmentPage(loaded, key, { row_start: rowStart, limit: 20 });
    header ||= page.header;
    rows.push(...page.rows);
    rowStart = page.next_start;
    hasMore = page.has_more;
    pages++;
    assert.ok(pages < 20, "分页读取不应陷入死循环");
  }
  assert.equal(rows.length, expectedRows);
  assert.equal(pages > 1, true, "测试数据确实跨越多个分页");
  assert.equal(JSON.stringify({ header, rows }).includes(root), false);

  const aggregate = await getProfilingSegmentAggregate(loaded, key, {});
  assert.equal(aggregate.nRows, expectedRows);
  assert.ok(aggregate.groups.length > 0);
  const runtime = loadProfilingApis();
  const expectedAggregate = runtime.stats.aggregate({
    rows: full.segment.rows,
    map: full.segment.map,
    minStart: full.segment.minStart,
    scope: runtime.stats.scopeAll(),
    sem: runtime.models.SEMANTICS,
  });
  const { source_version: aggregateVersion, ...aggregateResult } = aggregate;
  assert.ok(aggregateVersion);
  assert.deepEqual(JSON.parse(JSON.stringify(aggregateResult)), JSON.parse(JSON.stringify(expectedAggregate)));
  assert.equal(JSON.stringify(aggregate).includes(root), false);
  const pass = descriptor.segment.passes[0];
  const filteredAggregate = await getProfilingSegmentAggregate(loaded, key, {
    t0: pass.s,
    t1: pass.e,
    filter: "SparseAttention",
  });
  const filteredRows = [full.segment.rows[0]];
  for (let index = 1; index < full.segment.rows.length; index++) {
    const row = full.segment.rows[index];
    const relative = Number(row[full.segment.map.index.start]) - full.segment.minStart;
    const name = String(row[full.segment.map.index.name] || "").toLowerCase();
    if (relative >= pass.s && relative <= pass.e && name.includes("sparseattention")) filteredRows.push(row);
  }
  const expectedFiltered = runtime.stats.aggregate({
    rows: filteredRows,
    map: full.segment.map,
    minStart: 0,
    scope: runtime.stats.scopeAll(),
    sem: runtime.models.SEMANTICS,
  });
  const { source_version: filteredVersion, ...filteredResult } = filteredAggregate;
  assert.ok(filteredVersion);
  assert.deepEqual(JSON.parse(JSON.stringify(filteredResult)), JSON.parse(JSON.stringify(expectedFiltered)));

  const compactState = await getCompactProfilingState(loaded);
  const fullState = {
    rec: store.record,
    segs: new Map([[key, full.segment]]),
    sem: runtime.models.SEMANTICS,
    sel: { rk: key, kind: "file" },
    label: "整份文件",
    profile: null,
  };
  const compactModules = runtime.profiling.withState(compactState).get_module_breakdown({});
  const fullModules = runtime.profiling.withState(fullState).get_module_breakdown({});
  assert.deepEqual(JSON.parse(JSON.stringify(compactModules)), JSON.parse(JSON.stringify(fullModules)));

  const server = await createHttpServer({
    host: "127.0.0.1",
    port: 0,
    authMode: "none",
    mcpEnabled: false,
  });
  t.after(() => server.close());
  const base = `http://127.0.0.1:${server.port}`;
  const descriptorResponse = await fetch(
    `${base}/local-api/groups/large/profiling/segment/${encodeURIComponent(key)}?full=1`
  );
  const descriptorPayload = await descriptorResponse.json();
  assert.equal(descriptorPayload.mode, "paged");
  assert.equal(descriptorPayload.segment.rows, undefined);
  const pageResponse = await fetch(
    `${base}/local-api/groups/large/profiling/segment/${encodeURIComponent(key)}/page`,
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ source_version: descriptorPayload.source_version, row_start: 0, limit: 2 }),
    }
  );
  const pagePayload = await pageResponse.json();
  assert.equal(pageResponse.status, 200);
  assert.equal(pagePayload.rows.length, 2);
  const aggregateResponse = await fetch(
    `${base}/local-api/groups/large/profiling/segment/${encodeURIComponent(key)}/aggregate`,
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ source_version: descriptorPayload.source_version, filter: "" }),
    }
  );
  const aggregatePayload = await aggregateResponse.json();
  assert.equal(aggregateResponse.status, 200);
  assert.equal(aggregatePayload.nRows, expectedRows);
  assert.equal(aggregatePayload.rows, undefined);
});

test("流式合成状态与原完整解析的模块和 Chunk 对比一致", async (t) => {
  const root = await makeTempRoot();
  await addWebLinkCsvGroup(root, "run", "run");
  const previousRoot = process.env.PAE_MCP_DATA_ROOT;
  const previousThreshold = process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
  process.env.PAE_MCP_DATA_ROOT = root;
  delete process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
  t.after(async () => {
    if (previousRoot === undefined) delete process.env.PAE_MCP_DATA_ROOT;
    else process.env.PAE_MCP_DATA_ROOT = previousRoot;
    if (previousThreshold === undefined) delete process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES;
    else process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES = previousThreshold;
    await removeTempRoot(root);
  });

  const loaded = await loadGroup("run");
  const store = await getProfilingStore(loaded, { includeSnapshot: false });
  const runtime = loadProfilingApis();
  const fullSegs = new Map();
  for (const key of store.segment_keys) {
    const payload = await getProfilingSegmentPayload(loaded, key, { full: true });
    fullSegs.set(key, payload.segment);
  }
  const fullState = {
    rec: store.record,
    segs: fullSegs,
    sem: runtime.models.SEMANTICS,
    sel: { rk: store.segment_keys[0], kind: "file" },
    label: "整份文件",
    profile: null,
  };
  const compactState = await getCompactProfilingState(loaded);
  const fullModules = runtime.profiling.withState(fullState).get_module_breakdown({});
  const compactModules = runtime.profiling.withState(compactState).get_module_breakdown({});
  assert.deepEqual(JSON.parse(JSON.stringify(compactModules)), JSON.parse(JSON.stringify(fullModules)));
  const fullChunks = runtime.profiling.withState(fullState).compare_chunks({ a: 1, b: 2 });
  const compactChunks = runtime.profiling.withState(compactState).compare_chunks({ a: 1, b: 2 });
  assert.deepEqual(JSON.parse(JSON.stringify(compactChunks)), JSON.parse(JSON.stringify(fullChunks)));
});
