import test from "node:test";
import assert from "node:assert/strict";
import { fetchCheckpointRange } from "../src/lib/checkpoint-proxy.js";

test("权重代理固定访问 ModelScope 并透传 Range 响应", async () => {
  const calls = [];
  const upstreamBody = Buffer.alloc(65536, 7);
  const result = await fetchCheckpointRange({
    owner: "Eco-Tech",
    repo: "Qwen3.5-27B-w8a8-mtp",
    file: "quant_model_weights-00001-of-00009.safetensors",
    range: "bytes=0-65535",
  }, {
    fetchImpl: async (url, options) => {
      calls.push({ url, options });
      return new Response(upstreamBody, {
        status: 206,
        headers: {
          "content-type": "application/octet-stream",
          "content-range": "bytes 0-65535/4291131424",
        },
      });
    },
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "https://modelscope.cn/models/Eco-Tech/"
    + "Qwen3.5-27B-w8a8-mtp/resolve/master/quant_model_weights-00001-of-00009.safetensors");
  assert.equal(calls[0].options.headers.Range, "bytes=0-65535");
  assert.equal(result.status, 206);
  assert.equal(result.contentType, "application/octet-stream");
  assert.equal(result.contentRange, "bytes 0-65535/4291131424");
  assert.equal(Buffer.compare(result.body, upstreamBody), 0);
});

test("权重代理拒绝越权仓库、路径穿越和过大的 Range", async () => {
  const fetchImpl = async () => {
    throw new Error("非法请求不应访问上游");
  };
  await assert.rejects(
    fetchCheckpointRange({ owner: "../other", repo: "model", file: "model.safetensors", range: "bytes=0-7" }, { fetchImpl }),
    error => error.code === "invalid_argument",
  );
  await assert.rejects(
    fetchCheckpointRange({ owner: "owner", repo: "model", file: "../secret.json" }, { fetchImpl }),
    error => error.code === "invalid_argument",
  );
  await assert.rejects(
    fetchCheckpointRange({
      owner: "owner",
      repo: "model",
      file: "model.safetensors",
      range: "bytes=0-67108864",
    }, { fetchImpl }),
    error => error.code === "invalid_argument",
  );
});

test("ModelScope 网络失败返回可读 502，不把底层异常透给页面", async () => {
  const result = await fetchCheckpointRange({
    owner: "Eco-Tech",
    repo: "Qwen3.5-27B-w8a8-mtp",
    file: "quant_model_weights.index.json",
  }, {
    fetchImpl: async () => {
      throw new TypeError("fetch failed");
    },
  });
  assert.equal(result.status, 502);
  const payload = JSON.parse(result.body.toString("utf8"));
  assert.equal(payload.code, "weight_upstream_unreachable");
  assert.match(payload.message, /ModelScope/);
  assert.doesNotMatch(payload.message, /fetch failed|node_modules|https?:\/\//);
});
