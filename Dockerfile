FROM node:22-bookworm-slim

ENV NODE_ENV=production \
    PAE_GATEWAY_HOST=0.0.0.0 \
    PAE_GATEWAY_PORT=8787 \
    PAE_GATEWAY_STATE_FILE=/data/gateway-state.json

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY bin ./bin
COPY src ./src
COPY runtime ./runtime
COPY scripts ./scripts

RUN mkdir -p /data && chown node:node /data

USER node

VOLUME ["/data"]
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:8787/healthz').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "bin/pae-gateway.js"]
