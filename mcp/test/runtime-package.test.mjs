import test from "node:test";
import assert from "node:assert/strict";
import { access, readFile, readdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { callTool, connectServer } from "./helpers.mjs";
import { makeTempRoot, removeTempRoot, writeManifest } from "./fixtures.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));

test("运行包内包含计算引擎、页面和技能，不读取平台源码", async () => {
  for (const file of [
    "runtime/kv-calculator/index.html", "runtime/vllm-model-visualize/index.html",
    "runtime/vllm-scheduler/js/engine.js", "runtime/host-analysis/js/analyzer.js",
    "runtime/workload-analysis/js/parse.worker.js", "runtime/community-daily/features.js",
    "runtime/workload-analysis/index.html", "runtime/workload-analysis/js/ui.js",
    "runtime/host-analysis/index.html", "runtime/host-analysis/js/timeline.js",
    "runtime/guide/index.html", "runtime/guide/guide.css", "runtime/guide/img/overview.png",
    "runtime/skills/catalog.json",
    "runtime/workbench/index.html", "runtime/workbench/groups.css",
  ]) await access(path.join(root, file));
  for (const dir of ["src", "bin", "scripts"]) {
    for (const file of await readdir(path.join(root, dir), { recursive: true })) {
      if (!/\.m?js$/.test(file)) continue;
      const source = await readFile(path.join(root, dir, file), "utf8");
      assert.doesNotMatch(source, /REPO_ROOT|["'](?:frontend|backend)["']|\.\.\/\.\.\/\.\.\/(?:frontend|backend|skills)/, file);
    }
  }
});

test("独立服务从本地请求分布生成调度页面并完成仿真", async t => {
  const dataRoot = await makeTempRoot();
  t.after(() => removeTempRoot(dataRoot));
  const group = await writeManifest(dataRoot, "sample", {
    serviceLog: { plot: { path: "plot.html", name: "合成请求时间线" } },
  });
  const hovertext = [
    "TTFT(s): 0.00→0.16=0.16<br>Decode(s): 0.16→1.00=0.84<br>E2E(s): 0.00→1.00=1.00",
    "TTFT(s): 0.30→0.50=0.20<br>Decode(s): 0.50→1.30=0.80<br>E2E(s): 0.30→1.30=1.00",
  ];
  const plot = JSON.stringify([{ hovertext }]);
  await writeFile(path.join(group, "plot.html"), '<script>Plotly.newPlot("sample",' + plot + ')</script>', "utf8");
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: dataRoot, PAE_MCP_GROUP: "sample" } });
  t.after(() => transport.close());

  const simulation = await callTool(client, "simulate_scheduler", { mode: "open", rate: 2 });
  assert.equal(simulation.result.isError, undefined, simulation.text);
  assert.equal(simulation.data.metrics.done, 2);
  assert.ok(simulation.data.metrics.ttftMean > 0);
  const page = await callTool(client, "get_scheduler_simulator", {});
  assert.equal(page.data.ready, true);
  assert.equal(page.data.nReqs, 2);
  const { contents: [resource] } = await client.readResource({ uri: page.data.artifact.uri });
  assert.equal(resource.mimeType, "text/html");
  assert.doesNotMatch(resource.text, /<script src=|window\.parent|\/api\/v1\//);
});
