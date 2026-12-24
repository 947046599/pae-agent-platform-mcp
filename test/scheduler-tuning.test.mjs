import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { callTool, connectServer, TEST_HTTP_TOKEN } from "./helpers.mjs";
import { makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";

const engine = createRequire(import.meta.url)("../runtime/vllm-scheduler/js/engine.js");

async function setupGroup(root, group) {
  const dir = await writeManifest(root, group, {
    serviceLog: {
      plot: { path: "plot.html" },
      log: { path: "service.log" },
    },
  });
  const hovertext = Array.from({ length: 12 }, (_, index) => {
    const start = index / 10;
    const first = start + 0.18;
    const end = first + 1;
    return "TTFT(s): " + start + "→" + first + "=0.18<br>Decode(s): " +
      first + "→" + end + "=1<br>E2E(s): " + start + "→" + end + "=1.18";
  });
  await writeFile(path.join(dir, "plot.html"),
    '<script>Plotly.newPlot("sample",' + JSON.stringify([{ hovertext }]) + ')</script>');
  await writeFile(path.join(dir, "service.log"),
    "max_num_batched_tokens=4096 max_num_seqs=16 max_model_len=8192\nNPU KV cache size: 180224 tokens\n");
  return dir;
}

function pageInput(page) {
  return JSON.parse(page.match(/<script id="scheduler-input" type="application\/json">([\s\S]*?)<\/script>/)[1]);
}

test("一次仿真调优固定负载，应用后同组页面可复算结果，其他组没有这份参数", async t => {
  const root = await makeTempRoot();
  t.after(() => removeTempRoot(root));
  await setupGroup(root, "sample");
  await setupGroup(root, "other");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root, PAE_MCP_GROUP: "sample" } });
  t.after(() => transport.close());
  const { data: workbench } = await callTool(client, "get_workbench");
  const headers = { authorization: "Bearer " + TEST_HTTP_TOKEN };
  const getPage = async group => {
    const result = await fetch(workbench.base_url + "/run", {
      method: "POST", headers, body: JSON.stringify({ tool: "get_scheduler_simulator", args: { group } }),
    }).then(response => response.json());
    return pageInput(result.html);
  };

  const preview = await callTool(client, "optimize_scheduler", {});
  assert.equal(preview.result.isError, undefined, preview.text);
  assert.equal(preview.data.applied, false);
  assert.equal((await getPage("sample")).tuning, null);

  const tuning = await callTool(client, "optimize_scheduler", { apply: true });
  assert.equal(tuning.result.isError, undefined, tuning.text);
  const { applied, group, baseline, best, tested } = tuning.data;
  assert.equal(group, "sample");
  assert.equal(applied, true);
  assert.ok(tested <= 80);
  assert.equal(best.metrics.done, baseline.metrics.done);
  assert.equal(best.metrics.outTok, baseline.metrics.outTok);
  assert.ok(best.metrics.tpotMean < baseline.metrics.tpotMean);
  assert.equal(best.params.clientC, baseline.params.clientC);

  const page = await getPage("sample");
  assert.deepEqual(page.tuning.params, best.params);
  const calibration = engine.calibrate(page.plot, page.tuning.calibration.options);
  Object.assign(calibration, page.tuning.calibration.speed);
  const rendered = engine.simulate(calibration, page.tuning.params).metrics;
  assert.equal(rendered.tpotMean, best.metrics.tpotMean);
  assert.equal(rendered.ttftMean, best.metrics.ttftMean);
  const update = await fetch(workbench.base_url + "/scheduler-tuning?group=sample", { headers }).then(response => response.json());
  assert.equal(update.revision, page.tuning.revision);
  assert.equal((await getPage("other")).tuning, null);

  const firstToken = await callTool(client, "optimize_scheduler", { objective: "ttft", apply: true });
  assert.equal(firstToken.result.isError, undefined, firstToken.text);
  assert.equal(firstToken.data.applied, true);
  assert.equal(firstToken.data.objective, "ttft");
  assert.equal(firstToken.data.previous.metrics.ttftMean, best.metrics.ttftMean);
  assert.ok(firstToken.data.best.metrics.ttftMean < best.metrics.ttftMean);
  assert.equal(firstToken.data.best.params.clientC, best.params.clientC);
  assert.equal(firstToken.data.best.metrics.done, best.metrics.done);
  assert.equal((await getPage("sample")).tuning.objective, "ttft");
});
