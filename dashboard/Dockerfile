FROM node:22-bookworm-slim AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends python3 make g++ \
    && rm -rf /var/lib/apt/lists/*
COPY package.json package-lock.json ./
RUN npm_config_nodedir=/usr/local npm ci --no-audit --no-fund

COPY index.html tsconfig*.json vite.config.ts ./
COPY public/ public/
COPY shared/ shared/
COPY server/ server/
COPY web/ web/
RUN npm run build && npm prune --omit=dev --no-audit --no-fund \
    && chmod -R a+rX dist

FROM node:22-bookworm-slim
ENV NODE_ENV=production
WORKDIR /app

COPY --chmod=644 package.json config.example.json ./
COPY --from=builder /app/node_modules ./node_modules
# The compiled server imports dist/shared alongside dist/server and dist/web.
COPY --from=builder /app/dist ./dist

# Bare docker run needs a reachable listener and a writable database path.
RUN install -d -o node -g node /data \
    && printf '%s\n' '{"host":"0.0.0.0","database":"/data/monitor.sqlite","target_url":"http://host.docker.internal:8000"}' > config.local.json
USER node
EXPOSE 8899
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||8899)+'/api/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "dist/server/main.js"]
