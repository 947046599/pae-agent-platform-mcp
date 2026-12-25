import { startHttpServer } from "../src/http-server.js";

let instance = null;

async function close() {
  if (instance) await instance.close();
  process.exit(0);
}

process.on("SIGTERM", () => { void close(); });
process.on("SIGINT", () => { void close(); });

startHttpServer()
  .then((server) => {
    instance = server;
    process.stderr.write(`pae-local-data-plane 已启动 ${server.url} 会话上限=${server.config.maxSessions}\n`);
  })
  .catch((error) => {
    process.stderr.write(`pae-local-data-plane 启动失败：${error.message}\n`);
    process.exit(1);
  });
