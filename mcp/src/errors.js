export class ToolError extends Error {
  constructor(code, message, details) {
    super(message);
    this.name = "ToolError";
    this.code = code;
    this.details = details;
  }
}

export function errorResult(error) {
  if (error instanceof ToolError) {
    const body = { ok: false, error: { code: error.code, message: error.message } };
    if (error.details !== undefined) body.error.details = error.details;
    return { isError: true, result: body };
  }
  return { isError: true, result: { ok: false, error: { code: "internal_error", message: safeErrorMessage(error) } } };
}

export function safeErrorMessage(error) {
  const raw = error && error.message ? String(error.message) : String(error || "未知错误");
  return raw
    .replace(/[A-Za-z]:\\(?:[^\\\s:'"]+\\)*[^\\\s:'"]+/g, "<本地路径>")
    .replace(/\/(?:home|Users|root|tmp|var)\/[^\s'"]+/g, "<本地路径>")
    .slice(0, 500);
}
