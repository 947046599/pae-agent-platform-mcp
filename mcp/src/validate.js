import { ToolError } from "./errors.js";

function typeName(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (Number.isInteger(value)) return "integer";
  return typeof value;
}

function checkType(value, type) {
  if (type === "object") return value !== null && typeof value === "object" && !Array.isArray(value);
  if (type === "array") return Array.isArray(value);
  if (type === "integer") return typeof value === "number" && Number.isInteger(value);
  if (type === "number") return typeof value === "number" && Number.isFinite(value);
  if (type === "string") return typeof value === "string";
  if (type === "boolean") return typeof value === "boolean";
  return true;
}

function validateValue(value, schema, path) {
  if (schema.enum && !schema.enum.includes(value)) {
    throw new ToolError("invalid_argument", `${path} 必须是以下之一：${schema.enum.join("、")}`);
  }
  if (schema.type && !checkType(value, schema.type)) {
    throw new ToolError("invalid_argument", `${path} 类型错误，期望 ${schema.type}，实际 ${typeName(value)}`);
  }
  if (typeof value === "string") {
    if (schema.minLength !== undefined && value.length < schema.minLength) {
      throw new ToolError("invalid_argument", `${path} 长度不能小于 ${schema.minLength}`);
    }
    if (schema.maxLength !== undefined && value.length > schema.maxLength) {
      throw new ToolError("invalid_argument", `${path} 长度不能超过 ${schema.maxLength}`);
    }
    if (schema.pattern && !new RegExp(schema.pattern).test(value)) {
      throw new ToolError("invalid_argument", `${path} 格式不合法`);
    }
  }
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) {
      throw new ToolError("invalid_argument", `${path} 不能小于 ${schema.minimum}`);
    }
    if (schema.maximum !== undefined && value > schema.maximum) {
      throw new ToolError("invalid_argument", `${path} 不能大于 ${schema.maximum}`);
    }
  }
  if (schema.type === "array" && Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) {
      throw new ToolError("invalid_argument", `${path} 至少需要 ${schema.minItems} 项`);
    }
    if (schema.maxItems !== undefined && value.length > schema.maxItems) {
      throw new ToolError("invalid_argument", `${path} 最多允许 ${schema.maxItems} 项`);
    }
    if (schema.items) {
      value.forEach((item, index) => validateValue(item, schema.items, `${path ? path + "." : ""}${index}`));
    }
  }
  if (schema.type === "object" && value !== null && typeof value === "object" && !Array.isArray(value)) {
    const properties = schema.properties || {};
    if (schema.required) {
      for (const key of schema.required) {
        if (value[key] === undefined) {
          throw new ToolError("missing_argument", `缺少必填参数 ${path ? path + "." : ""}${key}`);
        }
      }
    }
    for (const [key, item] of Object.entries(value)) {
      if (!Object.prototype.hasOwnProperty.call(properties, key)) {
        if (schema.additionalProperties === false) {
          throw new ToolError("invalid_argument", `不支持的参数 ${path ? path + "." : ""}${key}`);
        }
        continue;
      }
      if (item === undefined || item === null) continue;
      validateValue(item, properties[key], `${path ? path + "." : ""}${key}`);
    }
  }
}

export function validateArgs(schema, rawArgs) {
  const args = rawArgs && typeof rawArgs === "object" && !Array.isArray(rawArgs) ? rawArgs : {};
  validateValue(args, schema, "");
  return args;
}
