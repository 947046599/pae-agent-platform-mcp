import zlib from "node:zlib";
import { ToolError } from "../errors.js";

const EOCD_SIG = 0x06054b50;
const CENTRAL_SIG = 0x02014b50;
const LOCAL_SIG = 0x04034b50;
const MAX_ENTRY_BYTES = 1024 * 1024 * 1024;
const MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024;

function normalizeName(name) {
  const cleaned = name.replace(/\\/g, "/").replace(/^\.\//, "");
  if (cleaned.startsWith("/") || cleaned.split("/").includes("..")) return null;
  return cleaned;
}

export class ZipArchive {
  constructor(buffer) {
    this.buffer = buffer;
    this.entries = new Map();
    this.parseDirectory();
  }

  parseDirectory() {
    const buf = this.buffer;
    let eocd = -1;
    const start = Math.max(0, buf.length - 65557);
    for (let i = buf.length - 22; i >= start; i -= 1) {
      if (buf.readUInt32LE(i) === EOCD_SIG) { eocd = i; break; }
    }
    if (eocd < 0) throw new ToolError("invalid_zip", "不是合法的 zip 文件（缺少目录结尾）");
    const count = buf.readUInt16LE(eocd + 10);
    const cdSize = buf.readUInt32LE(eocd + 12);
    const cdOffset = buf.readUInt32LE(eocd + 16);
    if (cdOffset + cdSize > buf.length) throw new ToolError("invalid_zip", "zip 中央目录超出文件范围");
    let pos = cdOffset;
    let total = 0;
    for (let i = 0; i < count; i += 1) {
      if (pos + 46 > buf.length || buf.readUInt32LE(pos) !== CENTRAL_SIG) {
        throw new ToolError("invalid_zip", "zip 中央目录损坏");
      }
      const flags = buf.readUInt16LE(pos + 8);
      const method = buf.readUInt16LE(pos + 10);
      const compressedSize = buf.readUInt32LE(pos + 20);
      const uncompressedSize = buf.readUInt32LE(pos + 24);
      const nameLen = buf.readUInt16LE(pos + 28);
      const extraLen = buf.readUInt16LE(pos + 30);
      const commentLen = buf.readUInt16LE(pos + 32);
      const localOffset = buf.readUInt32LE(pos + 42);
      const rawName = buf.toString("utf8", pos + 46, pos + 46 + nameLen);
      pos += 46 + nameLen + extraLen + commentLen;
      if (flags & 0x1) throw new ToolError("invalid_zip", "不支持加密 zip 条目");
      const name = normalizeName(rawName);
      if (!name) continue;
      if (name.endsWith("/")) continue;
      if (uncompressedSize > MAX_ENTRY_BYTES) throw new ToolError("input_too_large", "zip 内单个文件超过大小上限");
      total += uncompressedSize;
      if (total > MAX_TOTAL_BYTES) throw new ToolError("input_too_large", "zip 解压总大小超过上限");
      this.entries.set(name, { method, compressedSize, uncompressedSize, localOffset });
    }
  }

  names() {
    return Array.from(this.entries.keys());
  }

  has(name) {
    return this.entries.has(name);
  }

  read(name) {
    const entry = this.entries.get(name);
    if (!entry) return null;
    const buf = this.buffer;
    const pos = entry.localOffset;
    if (pos + 30 > buf.length || buf.readUInt32LE(pos) !== LOCAL_SIG) {
      throw new ToolError("invalid_zip", "zip 本地文件头损坏");
    }
    const nameLen = buf.readUInt16LE(pos + 26);
    const extraLen = buf.readUInt16LE(pos + 28);
    const dataStart = pos + 30 + nameLen + extraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > buf.length) throw new ToolError("invalid_zip", "zip 条目数据超出文件范围");
    const raw = buf.subarray(dataStart, dataEnd);
    let out;
    if (entry.method === 0) out = Buffer.from(raw);
    else if (entry.method === 8) out = zlib.inflateRawSync(raw, { maxOutputLength: MAX_ENTRY_BYTES });
    else throw new ToolError("invalid_zip", "zip 使用了不支持的压缩方式");
    if (entry.uncompressedSize >= 0 && out.length !== entry.uncompressedSize) {
      throw new ToolError("invalid_zip", "zip 条目解压大小与目录不一致");
    }
    return out;
  }

  readText(name) {
    const data = this.read(name);
    return data ? data.toString("utf8") : null;
  }
}

export function openZip(buffer) {
  return new ZipArchive(buffer);
}
