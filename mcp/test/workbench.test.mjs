import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { connectServer, callTool, TEST_HTTP_TOKEN } from "./helpers.mjs";

test("工作台与 MCP 共用挂载和选中组，重启后仍能读取，归档可恢复", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "pae-workbench-"));
  const env = { PAE_MCP_DATA_ROOT: root };
  const first = await connectServer({ env });
  t.after(() => first.transport.close());
  const manage = async args => (await callTool(first.client, "manage_workbench", args)).data;
  const initial = (await callTool(first.client, "get_workbench")).data;
  assert.ok(initial.ok);
  const url = initial.base_url;
  assert.equal((await fetch(url)).status, 200);
  assert.equal((await fetch(url + "/state")).status, 401);
  const headers = { authorization: "Bearer " + TEST_HTTP_TOKEN };
  assert.equal((await fetch(url + "/state", { headers: { ...headers, origin: "https://invalid.test" } })).status, 403);
  const group = "bench";
  assert.equal((await manage({ action: "create", group, name: "推理组" })).active, group);
  const file = await readFile(new URL("./fixtures/sample.ftrace", import.meta.url));
  const upload = await fetch(url + "/upload?group=bench&slot=host&name=sample.ftrace", { method: "POST", headers, body: file });
  assert.equal(upload.status, 200);
  assert.equal((await callTool(first.client, "get_host_context")).data.ok, true);
  assert.equal((await manage({ action: "mount", group, slot: "host", path: "../outside" })).ok, false);
  await manage({ action: "rename", group, name: "测试组" });
  const second = await connectServer({ env });
  t.after(() => second.transport.close());
  const saved = (await callTool(second.client, "get_workbench")).data;
  assert.equal(saved.active, group);
  assert.equal(saved.groups[0].name, "测试组");
  assert.equal(saved.groups[0].mounts.host, "sample.ftrace");
  assert.equal((await manage({ action: "archive", group })).active, null);
  assert.equal((await manage({ action: "restore", group })).groups[0].mounts.host, "sample.ftrace");
});

test("目录保留层级，P/D 挂载并发不丢失，网页可打开模型图和显存建模", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "pae-workbench-"));
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  t.after(() => transport.close());
  const group = "multi";
  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const headers = { authorization: "Bearer " + TEST_HTTP_TOKEN };
  const post = async (route, body) => (await fetch(url + route, { method: "POST", headers, body })).json();
  const run = (tool, args) => post("/run", JSON.stringify({ tool, args }));
  await run("manage_workbench", { group, action: "create" });
  const folder = new FormData();
  folder.append(encodeURIComponent("rank0/kernels.csv"), new Blob(["time,name"]), "kernels.csv");
  const report = await post("/upload?slot=profiling&group=multi&folder=1&name=profile", folder);
  assert.equal(report.groups[0].mounts.profiling, "profile");
  const manifest = JSON.parse(await readFile(path.join(root, group, "pae-group.json"), "utf8"));
  assert.equal(await readFile(path.join(root, group, manifest.profiling.path, "rank0/kernels.csv"), "utf8"), "time,name");
  await Promise.all(["logP","logD"].map(slot => post("/upload?group=multi&slot="+slot+"&name="+slot+".log","sample")));
  const current = (await callTool(client, "get_workbench_mounts")).data;
  assert.equal(current.groups[0].mounts.logD,"logD.log");
  assert.equal(current.groups[0].mounts.logP,"logP.log");
  assert.equal((await post("/upload?group=multi&slot=log&name=..%2Foutside","sample")).ok,false);
  const graph = await run("get_model_structure",{ model:"Qwen3.8-Flash-Next" });
  assert.ok(graph.html.includes("qwen3_8_flash_next"));
  const memory = await run("get_memory_calculator",{ model:"DeepSeek-V4-Flash-0731",device_type:"950DT",checkpoint_weight_gb_per_npu:39.599 });
  assert.ok(memory.html.includes('id="concurrency"'));
});

test("数据源选择器区分目录、明细 CSV、P/D 日志和各类文件限制", async () => {
  const html = await readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");
  const source = html.match(/<script id="upload-rules">([\s\S]*?)<\/script>/);
  assert.ok(source);
  const { runInNewContext } = await import("node:vm");
  const check = runInNewContext(source[1] + ";validateUpload");
  const sample = (name, size=10) => [{name,size}];
  assert.equal(check("profiling",sample("kernel_details_1.csv")),"");
  assert.match(check("profiling",sample("api_statistic.csv")),/kernel_detail/);
  assert.match(check("folder",sample("other.csv")),/kernel_detail/);
  assert.equal(check("folder",sample("kernel_details.csv")),"");
  assert.equal(check("plot",sample("plot.HTML")),"");
  assert.match(check("plot",sample("截图.png")),/HTML/i);
  assert.match(check("host",sample("trace.xlsx",513*1024**2)),/512/);
  assert.equal(check("logP",sample("vllm.log")),"");
  assert.equal(check("logD",sample("worker.txt")),"");
  assert.match(check("stats",sample("a.md",0)),/空/);
});

test("添加数据源时禁用已添加的类型，P/D 日志只允许补齐缺少的一侧", async () => {
  const html = await readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");
  const { runInNewContext } = await import("node:vm");
  const element = (tag, text = "") => ({
    tag, text, disabled: false, children: [],
    append(...children) { this.children.push(...children); },
    setAttribute() {},
  });
  let controls;
  const dialogNodes = new Map();
  const context = {
    node: element,
    button: (text, click) => ({ ...element("button", text), click }),
    dialog: (_title, shown) => { controls = shown; },
    el: id => {
      if (!dialogNodes.has(id)) dialogNodes.set(id, { classList: { add() {} } });
      return dialogNodes.get(id);
    },
    slots: { log: "混部日志", logP: "P 节点日志", logD: "D 节点日志" },
  };
  const rules = html.match(/<script id="upload-rules">([\s\S]*?)<\/script>/)[1];
  const selector = html.slice(html.indexOf("const sourceCards="), html.indexOf("function report("));
  const upload = runInNewContext(rules + selector + ";upload", context);
  upload({ name: "合成组", mounts: { profiling: "双卡目录", logP: "prefill.log" } });
  const choices = controls.filter(control => control.tag === "button");
  const [profiling, logs, plot] = choices;
  assert.equal(profiling.disabled, true);
  assert.ok(profiling.children.some(child => child.text.includes("已添加")));
  assert.equal(plot.disabled, false);
  assert.ok(plot.children.some(child => child.text.includes("待添加")));
  assert.equal(logs.disabled, false);
  assert.ok(logs.children.some(child => child.text.includes("prefill.log")));
  logs.click();
  const logOptions = controls.find(control => control.children.some(child => child.tag === "button")).children;
  assert.deepEqual(logOptions.map(option => option.disabled), [true, true, false]);
  assert.ok(logOptions[1].text.includes("已添加"));
  assert.equal(controls.some(control => control.tag === "input"), true);

  for (const mounts of [{ log: "mixed.log" }, { logP: "prefill.log", logD: "decode.log" }]) {
    upload({ name: "合成组", mounts });
    assert.equal(controls.filter(control => control.tag === "button")[1].disabled, true);
  }
});

test("工作台补交拒绝覆盖已挂载文件和切换日志模式，缺少的 P/D 日志仍可添加", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "pae-workbench-"));
  const { client, transport } = await connectServer({ env: { PAE_MCP_DATA_ROOT: root } });
  t.after(() => transport.close());
  const group = "add-only";
  const { data: { base_url: url } } = await callTool(client, "get_workbench");
  const headers = { authorization: "Bearer " + TEST_HTTP_TOKEN };
  const upload = (slot, name) => fetch(`${url}/upload?group=${group}&slot=${slot}&name=${name}&add=1`, {
    method: "POST", headers, body: "mock source",
  });
  await callTool(client, "manage_workbench", { action: "create", group });
  const submissions = await Promise.all([upload("logP", "prefill.log"), upload("logP", "other-prefill.log")]);
  assert.deepEqual(submissions.map(response => response.status).sort(), [200, 400]);
  const rejected = submissions.find(response => response.status === 400);
  assert.match((await rejected.json()).message, /已添加/);
  const firstLog = submissions[0].ok ? "prefill.log" : "other-prefill.log";
  const mixed = await upload("log", "mixed.log");
  assert.equal(mixed.status, 400);
  assert.match((await mixed.json()).message, /互斥/);
  const decode = await upload("logD", "decode.log");
  assert.equal(decode.status, 200);
  assert.deepEqual((await decode.json()).groups[0].mounts, { logP: firstLog, logD: "decode.log" });
});

test("工作台按网页版顺序展示六项分析，独立分析可直接打开", async () => {
  const html = await readFile(new URL("../runtime/workbench/index.html", import.meta.url), "utf8");
  const { runInNewContext } = await import("node:vm");
  const buttons = [], opened = [];
  const render = runInNewContext(html.slice(html.indexOf("async function openAnalysis("),html.indexOf('el("login").onsubmit'))+";renderTools", {
    el:()=>({replaceChildren(){},append(){}}),node:(_,text)=>({isConnected:true,text}),
    button:(_,click)=>{
      const tile = { click, disabled: false, append(_status,title){ this.title = title.text; } };
      buttons.push(tile);
      return tile;
    },
    run:async(tool,args)=>tool==="get_memory_context"?{params:{model:"Qwen3-32B",device_type:"A2"}}:{tool,args},
    show:(title,result)=>opened.push(result),
    pageIds:{},liveContext:{open(){}},
  });
  const tile = title => buttons.find(button => button.title === title);
  render({group:"demo",mounts:{}});
  assert.deepEqual(buttons.map(button => button.title), ["AI负载分析", "显存计算", "调度仿真", "Host分析", "模型结构分析", "社区日报"]);
  assert.equal(tile("AI负载分析").disabled,false);
  assert.equal(tile("Host分析").disabled,false);
  await tile("显存计算").click();
  await tile("模型结构分析").click();
  await tile("调度仿真").click();
  assert.equal(opened[0].args.model,"Qwen3-32B");
  assert.equal(opened[0].args.device_type,"A2");
  assert.equal(opened[1].tool,"get_model_structure");
  assert.equal(opened[2].tool,"get_scheduler_simulator");
  assert.equal(opened[2].args.group,"demo");
  await tile("AI负载分析").click();
  assert.equal(opened[3].tool,"get_workload_analyzer");
  assert.equal(opened[3].args.group,"demo");
  await tile("Host分析").click();
  assert.equal(opened[4].tool,"get_host_analyzer");
  assert.equal(opened[4].args.group,"demo");
  buttons.length = 0;
  render();
  await tile("显存计算").click();
  assert.equal(opened[5].args.device_type,"950DT");
});

test("工作台首屏直接返回表单和进度组件，权重请求改由父页同源转发", async t => {
  const { renderWorkbenchMemory } = await import("../src/tools/memory-calculator.js");
  const fetchMock = t.mock.method(globalThis, "fetch", async () => { throw Error("首屏不应请求权重"); });
  const html = await renderWorkbenchMemory({model:"DeepSeek-V4-Flash-0731",device_type:"950DT",tp:4,dp:2});
  assert.equal(fetchMock.mock.callCount(),0);
  assert.ok(html.includes('id="weight-progress"'));
  assert.ok(html.includes('id="form-parallel"'));
  assert.ok(html.includes('"snapshot":null'));
  assert.ok(html.includes('"proxy":true'));
  assert.ok(html.includes("pae-workbench-checkpoint"));
  assert.ok(html.includes('"tp":4'));
  assert.ok(html.includes('"dp":2'));
});
