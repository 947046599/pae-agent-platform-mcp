import { ToolError } from "../errors.js";

const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const FILE_SEGMENT_PATTERN = /^[A-Za-z0-9._-]+$/;
const RANGE_PATTERN = /^bytes=(\d+)-(\d+)$/;
const JSON_LIMIT = 48 * 1024 * 1024;
const RANGE_LIMIT = 64 * 1024 * 1024;
const RANGE_TIMEOUT_MS = 30_000;
const INDEX_TIMEOUT_MS = 180_000;

function invalid(message) {
  return new ToolError("invalid_argument", message);
}

function validatedName(value, label) {
  if (typeof value !== "string" || !NAME_PATTERN.test(value)) {
    throw invalid(`${label} 不合法`);
  }
  return value;
}

function validatedFile(value) {
  if (typeof value !== "string" || value.length > 256) throw invalid("权重文件名不合法");
  const parts = value.split("/");
  if (parts.some(part => !FILE_SEGMENT_PATTERN.test(part) || part === "." || part === "..")) {
    throw invalid("权重文件名不合法");
  }
  if (!/\.(?:json|safetensors)$/i.test(value)) throw invalid("只允许读取权重索引和 safetensors 分片");
  return value;
}

function validatedRange(value, file) {
  if (value === undefined || value === null || value === "") {
    if (!/\.json$/i.test(file)) throw invalid("读取权重分片必须指定有限的 Range");
    return null;
  }
  const match = RANGE_PATTERN.exec(String(value));
  if (!match) throw invalid("Range 格式不合法");
  const start = Number(match[1]);
  const end = Number(match[2]);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) {
    throw invalid("Range 范围不合法");
  }
  if (end - start + 1 > RANGE_LIMIT) throw invalid("Range 单次读取超过上限");
  return `bytes=${start}-${end}`;
}

function checkpointUrl(owner, repo, file) {
  const encodedFile = file.split("/").map(encodeURIComponent).join("/");
  return `https://modelscope.cn/models/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`
    + `/resolve/master/${encodedFile}`;
}

async function readLimited(response, limit) {
  if (!response.body) return Buffer.alloc(0);
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > limit) {
      await reader.cancel();
      throw invalid("ModelScope 返回的权重数据超过读取上限");
    }
    chunks.push(Buffer.from(value));
  }
  return Buffer.concat(chunks, total);
}

function jsonResponse(status, code, message) {
  return {
    status,
    contentType: "application/json; charset=utf-8",
    contentRange: "",
    body: Buffer.from(JSON.stringify({ ok: false, code, message }), "utf8"),
  };
}

export async function fetchCheckpointRange(query, options = {}) {
  const owner = validatedName(query?.owner, "权重仓库 owner");
  const repo = validatedName(query?.repo, "权重仓库 repo");
  const file = validatedFile(query?.file);
  const range = validatedRange(query?.range, file);
  const fetchImpl = options.fetchImpl || fetch;
  const timeoutMs = range ? RANGE_TIMEOUT_MS : INDEX_TIMEOUT_MS;
  let response;
  try {
    response = await fetchImpl(checkpointUrl(owner, repo, file), {
      headers: range ? { Range: range } : {},
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch {
    return jsonResponse(502, "weight_upstream_unreachable", "ModelScope 权重服务暂不可达，请稍后重试");
  }
  let body;
  try {
    body = await readLimited(response, range ? RANGE_LIMIT + 1 : JSON_LIMIT);
  } catch (error) {
    if (error instanceof ToolError) return jsonResponse(502, error.code, error.message);
    return jsonResponse(502, "weight_upstream_read_failed", "ModelScope 权重响应读取失败，请稍后重试");
  }
  return {
    status: response.status,
    contentType: response.headers.get("content-type") || "application/octet-stream",
    contentRange: response.headers.get("content-range") || "",
    body,
  };
}
