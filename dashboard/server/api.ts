import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import fastifyStatic from '@fastify/static';
import Fastify, { type FastifyRequest } from 'fastify';
import type { DashboardConfigResponse, Ingress } from '../shared/types.js';
import type { CollectorManager, TargetCollector } from './collector.js';
import { InvalidCursor } from './history.js';
import {
  getWorkerEventsRecent,
  getWorkerInfo,
  getWorkerRequests,
  getWorkerSnapshot,
  setStepTiming,
  setWorkerStepTiming,
  UpstreamError,
  validWorkerId,
  type RequestParams,
} from './ninfer_client.js';

type Query = Record<string, string | undefined>;
type TargetRoute = { Params: { tid: string }; Querystring: Query };
type WorkerRoute = { Params: { tid: string; wid: string }; Querystring: Query };

class ApiError extends Error {
  constructor(
    readonly statusCode: number,
    message: string,
  ) {
    super(message);
  }
}

function integer(
  value: string | undefined,
  fallback: number,
  min = 0,
  max = Number.MAX_SAFE_INTEGER,
) {
  if (value === undefined || value === '') return fallback;
  const parsed = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(parsed) || parsed < min || parsed > max)
    throw new ApiError(400, 'Invalid numeric query parameter');
  return parsed;
}

function range(q: Query, defaultSpan: number) {
  const to = integer(q.to, Date.now());
  const from = integer(q.from, Math.max(0, to - defaultSpan));
  if (from > to) throw new ApiError(400, 'Invalid time range');
  return { from, to };
}

function target(manager: CollectorManager, req: FastifyRequest<TargetRoute>): TargetCollector {
  const result = manager.get(req.params.tid);
  if (!result) throw new ApiError(404, 'Unknown target');
  if (Object.values(req.query).some((value) => typeof value !== 'string'))
    throw new ApiError(400, 'Expected a single value per query parameter');
  return result;
}

function requireSession(manager: CollectorManager, t: TargetCollector, query: Query) {
  const id =
    query.session ||
    t.descriptor().sessionId ||
    manager.history.sessions(t.config.id)[0]?.sessionId;
  if (!id) throw new ApiError(404, 'No session available');
  return id;
}

function worker(manager: CollectorManager, req: FastifyRequest<WorkerRoute>) {
  const t = target(manager, req);
  if (t.descriptor().service !== 'router') throw new ApiError(400, 'Expected a router target');
  if (!validWorkerId(req.params.wid)) throw new ApiError(400, 'Invalid worker id');
  return [t.config.url, req.params.wid] as const;
}

function enabled(body: unknown): boolean {
  if (
    !body ||
    typeof body !== 'object' ||
    Object.keys(body).length !== 1 ||
    !('enabled' in body) ||
    typeof body.enabled !== 'boolean'
  )
    throw new ApiError(400, 'Expected a boolean enabled field');
  return body.enabled;
}

function requestParams(query: Query): RequestParams {
  const { state, ingress } = query;
  if (state && !['all', 'active', 'recent', 'failed'].includes(state))
    throw new ApiError(400, 'Invalid request state');
  if (ingress && !['direct', 'mux_prefill', 'mux_decode', 'mux_unified', 'all'].includes(ingress))
    throw new ApiError(400, 'Invalid ingress');
  return {
    state: (state || 'all') as RequestParams['state'],
    limit: integer(query.limit, 512, 1, 512),
    ingress: ingress && ingress !== 'all' ? (ingress as Ingress) : undefined,
  };
}

function proxySignal() {
  return AbortSignal.timeout(6500);
}

export function createApi(manager: CollectorManager, webRoot = resolve('dist/web')) {
  const app = Fastify();
  const { history, config } = manager;
  app.addHook('onRequest', async (req, reply) => {
    if (req.url.startsWith('/api/')) reply.header('Cache-Control', 'no-store');
  });
  app.setErrorHandler((error, req, reply) => {
    if (error instanceof ApiError)
      return reply.code(error.statusCode).send({ error: error.message });
    if (error instanceof InvalidCursor) return reply.code(400).send({ error: error.message });
    if (error instanceof UpstreamError)
      return reply
        .code(error.status >= 400 && error.status < 500 ? error.status : 502)
        .send({ error: error.message });
    if (error instanceof Error && error.name === 'TimeoutError')
      return reply.code(504).send({ error: 'Upstream timeout' });
    if (error instanceof TypeError && error.message === 'fetch failed')
      return reply.code(502).send({ error: 'Upstream unavailable' });
    if (
      error instanceof Error &&
      'statusCode' in error &&
      typeof error.statusCode === 'number' &&
      error.statusCode < 500
    )
      return reply.code(error.statusCode).send({ error: 'Invalid request' });
    req.log.error(error);
    return reply.code(500).send({ error: 'Dashboard request failed' });
  });

  app.get('/api/health', async (_req, reply) => {
    const ok = history.healthy();
    return reply.code(ok ? 200 : 503).send({ ok });
  });
  app.get('/api/config', async (): Promise<DashboardConfigResponse> => ({
    defaultTheme: config.defaultTheme,
    themes: config.themes,
    targets: manager.list(),
    samplingIntervalMs: config.samplingIntervalMs,
    fineHistoryHours: config.fineHistoryHours,
    historyDays: config.historyDays,
  }));
  app.get('/api/targets', async () => manager.list());

  const prefix = '/api/targets/:tid';
  app.get<TargetRoute>(prefix + '/live', async (req) => target(manager, req).live());
  app.get<TargetRoute>(prefix + '/sessions', async (req) =>
    history.sessions(target(manager, req).config.id),
  );
  app.get<TargetRoute>(prefix + '/history', async (req) => {
    const t = target(manager, req);
    const { from, to } = range(req.query, 60_000);
    const result = await history.query(
      t.config.id,
      requireSession(manager, t, req.query),
      from,
      to,
      integer(req.query.points, 600, 1, 5000),
      req.signal,
      integer(req.query.include_buckets, 0, 0, 1) === 1,
    );
    if (!result) throw new ApiError(404, 'Unknown session');
    return result;
  });
  app.get<TargetRoute>(prefix + '/requests', async (req) => {
    const t = target(manager, req);
    const q = req.query;
    const session = requireSession(manager, t, q);
    return history.requestPage(
      t.config.id,
      session,
      {
        ...range(q, config.historyDays * 86_400_000),
        limit: integer(q.limit, 100, 1, 512),
        state: q.state,
        route_mode: q.route_mode,
        ingress: q.ingress,
        q: q.q,
        cursor: q.cursor,
        model: q.model,
        api: q.api,
        worker: q.worker,
      },
      t.activeRequests(session),
    );
  });
  app.get<TargetRoute>(prefix + '/events', async (req) => {
    const t = target(manager, req);
    const q = req.query;
    return history.eventPage(t.config.id, requireSession(manager, t, q), {
      ...range(q, config.historyDays * 86_400_000),
      limit: integer(q.limit, 100, 1, 512),
      level: q.level,
      component: q.component,
      q: q.q,
      cursor: q.cursor,
      request_id: q.request_id ? integer(q.request_id, 0) : undefined,
    });
  });
  app.post<TargetRoute>(prefix + '/step-timing', async (req) => {
    const t = target(manager, req);
    if (t.descriptor().service !== 'serve') throw new ApiError(400, 'Expected a serve target');
    return setStepTiming(t.config.url, enabled(req.body), proxySignal());
  });

  const workers = prefix + '/workers/:wid';
  app.get<WorkerRoute>(workers + '/info', async (req) =>
    getWorkerInfo(...worker(manager, req), proxySignal()),
  );
  app.get<WorkerRoute>(workers + '/snapshot', async (req) => {
    const { detail } = req.query;
    if (detail && detail !== 'full' && detail !== 'compact')
      throw new ApiError(400, 'Invalid detail');
    return getWorkerSnapshot(...worker(manager, req), proxySignal(), detail === 'compact');
  });
  app.get<WorkerRoute>(workers + '/requests', async (req) =>
    getWorkerRequests(...worker(manager, req), proxySignal(), requestParams(req.query)),
  );
  app.get<WorkerRoute>(workers + '/events/recent', async (req) =>
    getWorkerEventsRecent(
      ...worker(manager, req),
      proxySignal(),
      integer(req.query.limit, 64, 1, 512),
      integer(req.query.since_seq, 0),
    ),
  );
  app.post<WorkerRoute>(workers + '/step-timing', async (req) =>
    setWorkerStepTiming(...worker(manager, req), enabled(req.body), proxySignal()),
  );

  if (existsSync(resolve(webRoot, 'index.html'))) app.register(fastifyStatic, { root: webRoot });
  return app;
}
