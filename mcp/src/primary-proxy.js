import http from "node:http";
import https from "node:https";

const HTML_LIMIT = 8 * 1024 * 1024;

function proxyResponse(res, upstreamResponse) {
  const status = upstreamResponse.statusCode || 502;
  const type = String(upstreamResponse.headers["content-type"] || "");
  if (status < 200 || status >= 300 || !type.toLowerCase().includes("text/html")) {
    res.writeHead(status, upstreamResponse.headers);
    upstreamResponse.pipe(res);
    return;
  }
  const chunks = [];
  let size = 0;
  upstreamResponse.on("data", chunk => {
    size += chunk.length;
    if (size > HTML_LIMIT) {
      upstreamResponse.destroy();
      if (!res.headersSent) {
        res.writeHead(502, { "content-type": "text/plain; charset=utf-8" });
        res.end("原页面响应过大");
      }
      return;
    }
    chunks.push(chunk);
  });
  upstreamResponse.on("end", () => {
    if (res.writableEnded) return;
    let html = Buffer.concat(chunks).toString("utf8");
    if (!html.includes('/local-api/page-bridge.js')) {
      const script = `<script src="/local-api/page-bridge.js" defer></script>`;
      html = /<\/body>/i.test(html) ? html.replace(/<\/body>/i, `${script}</body>`) : html + script;
    }
    const headers = { ...upstreamResponse.headers };
    delete headers["content-length"];
    delete headers["content-encoding"];
    delete headers["transfer-encoding"];
    delete headers["content-security-policy"];
    delete headers["content-security-policy-report-only"];
    headers["content-length"] = Buffer.byteLength(html);
    res.writeHead(status, headers);
    res.end(html);
  });
}

export function proxyPrimary(req, res, baseUrl) {
  const upstream = new URL(baseUrl);
  const transport = upstream.protocol === "https:" ? https : http;
  const basePath = upstream.pathname.replace(/\/+$/, "");
  const headers = { ...req.headers, host: upstream.host, "accept-encoding": "identity" };
  const upstreamReq = transport.request({
    protocol: upstream.protocol,
    hostname: upstream.hostname,
    port: upstream.port || undefined,
    method: req.method,
    path: basePath + (req.url || "/"),
    headers,
  }, upstreamResponse => proxyResponse(res, upstreamResponse));
  upstreamReq.on("error", () => {
    if (!res.headersSent) {
      res.writeHead(502, { "content-type": "text/plain; charset=utf-8" });
      res.end("原平台页面当前不可用");
    } else {
      res.destroy();
    }
  });
  req.pipe(upstreamReq);
}
