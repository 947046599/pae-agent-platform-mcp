import test from "node:test";
import assert from "node:assert/strict";
import { connectServer, callTool } from "./helpers.mjs";

test("HTTP 无需平台或数据根即可读取独立模型结构图", async (t) => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());

  const { tools } = await client.listTools();
  assert.ok(tools.some((tool) => tool.name === "get_model_structure"));

  const [byAlias, byLabel] = await Promise.all([
    callTool(client, "get_model_structure", { model: "GLM-5.3" }),
    callTool(client, "get_model_structure", { model: "GLM5.2 / GLM5.3", version: "0.30" }),
  ]);
  assert.equal(byAlias.result.isError, undefined, byAlias.text);
  assert.equal(byLabel.result.isError, undefined, byLabel.text);
  assert.deepEqual(byAlias.data, byLabel.data);
  const { artifact, model, model_id, version } = byAlias.data;
  assert.equal(model, "GLM5.2 / GLM5.3");
  assert.equal(model_id, "glm5");
  assert.equal(version, "0.30");
  assert.equal(artifact.local_path, undefined);

  const linked = byAlias.result.content.find((item) => item.type === "resource_link");
  assert.equal(linked.uri, artifact.uri);
  assert.equal(linked.mimeType, "text/html");
  assert.equal(linked.name, artifact.name);
  const { resources } = await client.listResources();
  assert.ok(resources.some((item) => item.uri === artifact.uri));
  assert.ok(resources.some((item) => item.title.includes("Qwen3.8-Flash-Next")));

  const { contents: [{ text: html, mimeType }] } = await client.readResource({ uri: artifact.uri });
  assert.equal(mimeType, "text/html");
  assert.match(html, /<body\b[^>]*data-model="glm5"[^>]*data-version="0\.30"/);
  assert.match(html, /npu_mla_prolog_v3/);
  assert.match(html, /qwen3_8_flash_next/);
  assert.doesNotMatch(html, /<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=/i);
  await assert.rejects(client.readResource({ uri: "file:///arbitrary.html" }), /模型结构图资源/);

  const qwen = await callTool(client, "get_model_structure", { model: "Qwen3.8-27B" });
  assert.equal(qwen.result.isError, undefined, qwen.text);
  assert.equal(qwen.data.model_id, "qwen3_x_27B");
});

test("模型不可用、名称有歧义和版本不存在时给出可选项", async (t) => {
  const { client, transport } = await connectServer();
  t.after(() => transport.close());

  const unknown = await callTool(client, "get_model_structure", { model: "GLM-5.3-Flash" });
  assert.equal(unknown.data.error.code, "model_structure_not_found");
  assert.ok(unknown.data.error.details.models.some((model) => model.id === "glm5"));

  const ambiguous = await callTool(client, "get_model_structure", { model: "DeepSeek-V4" });
  assert.equal(ambiguous.data.error.code, "model_structure_ambiguous");
  assert.ok(ambiguous.data.error.details.models.some((model) => model.id === "deepseek_v4_pro"));

  const version = await callTool(client, "get_model_structure", { model: "GLM5.2", version: "0.29" });
  assert.equal(version.data.error.code, "model_structure_version_not_found");
  assert.deepEqual(version.data.error.details.versions, ["0.30"]);
});
