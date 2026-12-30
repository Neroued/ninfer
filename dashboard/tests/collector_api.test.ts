import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { resolve } from 'node:path';
import test, { type TestContext } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { createApi } from '../server/api.js';
import { CollectorManager } from '../server/collector.js';
import { parseConfig } from '../server/config.js';
import { History } from '../server/history.js';
import { getWorkerInfo } from '../server/ninfer_client.js';
import type { Service, TargetLiveState } from '../shared/types.js';
import {
  envelope,
  event,
  metrics,
  request,
  routerInfo,
  routerSnapshot,
  serveInfo,
  serveSnapshot,
} from './fixtures.js';

async function until(check: () => boolean, label: string) {
  const deadline = performance.now() + 7000;
  while (!check()) {
    if (performance.now() > deadline) assert.fail(`Timed out waiting for ${label}`);
    await sleep(20);
  }
}

async function mockService(t: TestContext, service: Service) {
  const streams = new Set<ServerResponse>();
  const state = {
    started: Date.now() - 10_000,
    sample: 0,
    metricSample: 0,
    offline: false,
    warmWorker: false,
    timing: true,
    paths: [] as string[],
    resumes: [] as string[],
    backfills: [] as number[],
    events: [event(1, Date.now() - 500)],
    recent: [request(1, Date.now() - 300)],
  };
  const server = createServer(async (req, res) => {
    const path = req.url!;
    state.paths.push(path);
    if (state.offline) {
      res.writeHead(503).end();
      return;
    }
    const address = new URL(path, 'http://localhost');
    const worker = address.pathname.includes('/workers/node:1/');
    const route = address.pathname.replace('/workers/node:1/', '/');
    const scope = worker ? 'serve' : service;
    const now = Date.now();
    function json(value: unknown) {
      const text = JSON.stringify(value).replace(
        '"numeric_instance_id":1,',
        '"numeric_instance_id":18446744073709551613,',
      );
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(text);
    }
    if (worker && service !== 'router') {
      res.writeHead(404).end();
      return;
    }
    switch (route) {
      case '/obs/info':
        return json(scope === 'serve' ? serveInfo(state.started) : routerInfo(state.started));
      case '/obs/snapshot': {
        if (!worker) state.sample++;
        const s =
          scope === 'serve' ? serveSnapshot(state.sample, now) : routerSnapshot(state.sample, now);
        s.uptime_seconds = (now - state.started) / 1000;
        s.latest_event_seq = state.events.at(-1)?.seq ?? 0;
        if (s.service === 'serve') {
          s.instance.step_timing_enabled = s.step_timing.enabled = state.timing;
          if (address.searchParams.get('detail') === 'compact') {
            delete s.context.shards;
            delete s.steps.decode_by_batch;
          }
        } else if (state.warmWorker) {
          s.workers.push({ ...s.workers[0], instance_id: 'warm' });
          s.cluster_totals.committed_decode_tokens += 50_000;
        }
        return json(s);
      }
      case '/obs/requests': {
        const recent = state.recent.map((r) =>
          scope === 'router' ? { ...r, ingress: 'router', route_mode: 'pd' } : r,
        );
        return json({
          ...envelope(scope, now),
          active: [request(500, now - 50, 'queued')],
          recent,
        });
      }
      case '/metrics':
        // The metrics and snapshot requests race on separate connections.
        return res
          .writeHead(200, { 'Content-Type': 'text/plain; version=0.0.4' })
          .end(metrics(scope, ++state.metricSample));
      case '/obs/events/recent': {
        const since = Number(address.searchParams.get('since_seq') ?? 0);
        state.backfills.push(since);
        return json({
          ...envelope(scope, now),
          latest_seq: state.events.at(-1)?.seq ?? 0,
          events: state.events.filter((e) => e.seq > since),
        });
      }
      case '/obs/events':
        state.resumes.push(String(req.headers['last-event-id']));
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(': connected\n\n');
        streams.add(res);
        res.on('close', () => streams.delete(res));
        return;
      case '/admin/step-timing': {
        if (scope !== 'serve' || req.method !== 'POST') {
          res.writeHead(404).end();
          return;
        }
        let body = '';
        for await (const chunk of req) body += chunk;
        state.timing = JSON.parse(body).enabled;
        return json({ step_timing_enabled: state.timing });
      }
      default:
        res.writeHead(404).end();
    }
  });
  server.listen(0, 'localhost');
  await once(server, 'listening');
  t.after(async () => {
    server.close();
    server.closeAllConnections();
    await once(server, 'close');
  });
  function cut() {
    for (const res of streams) res.end();
    streams.clear();
  }
  function publish(seq: number) {
    const row = event(seq, Date.now());
    state.events.push(row);
    for (const res of streams) {
      res.write(`id: ${seq}\nevent: ${row.event}\nda`);
      res.write(`ta: ${JSON.stringify(row)}\n\n`);
    }
  }
  const url = 'http://localhost:' + (server.address() as AddressInfo).port;
  return { state, url, cut, publish };
}

test('multi-target HTTP, diagnostics, worker reads, SSE replay, service restarts and disconnect isolation', async (t) => {
  const serve = await mockService(t, 'serve');
  const router = await mockService(t, 'router');
  const config = parseConfig({
    sampling_interval_ms: 500,
    targets: [
      { id: 'local', name: 'Engine', url: serve.url },
      { id: 'pool', name: 'Cluster', url: router.url, request_poll_interval_ms: 3000 },
    ],
  });
  const history = new History(':memory:');
  const manager = new CollectorManager(config, history);
  mkdirSync('.agent-tmp', { recursive: true });
  const web = mkdtempSync(resolve('.agent-tmp/web-'));
  writeFileSync(resolve(web, 'index.html'), '<main>Dashboard</main>');
  const app = createApi(manager, web);
  t.after(async () => {
    await app.close();
    await manager.stop();
    history.close();
    rmSync(web, { recursive: true, force: true });
  });
  const local = manager.get('local')!,
    pool = manager.get('pool')!;
  const api = '/api/targets/';
  const get = (url: string) => app.inject({ url });
  const post = (url: string, payload: object) => app.inject({ method: 'POST', url, payload });
  const address = await app.listen({ host: 'localhost', port: 0 });
  assert.equal((await fetch(address + '/api/health')).status, 200);
  assert.equal((await get('/')).body, '<main>Dashboard</main>');
  manager.start();
  await until(
    () =>
      [local, pool].every(
        (c) =>
          c.live().eventsConnected &&
          c.live().recentRequests.length &&
          c.live().histograms.ttft.count > 0,
      ),
    'both targets',
  );
  const conf = await get('/api/config');
  assert.equal(conf.headers['cache-control'], 'no-store');
  assert.deepEqual(
    conf.json().themes.map((th: { id: string }) => th.id),
    ['paper', 'ember'],
  );
  const targets = (await get('/api/targets')).json();
  assert.deepEqual(
    targets.map((item: TargetLiveState) => item.service),
    ['serve', 'router'],
  );
  assert.equal(targets[0].url, undefined);
  assert.equal(targets[1].requestPollIntervalMs, 3000);
  assert.equal(router.state.paths.filter((p) => p.startsWith('/obs/requests')).length, 1);
  assert.ok(serve.state.paths.includes('/obs/requests?state=all&limit=512'));
  for (const [id, service] of [
    ['local', 'serve'],
    ['pool', 'router'],
  ]) {
    const prefix = api + id;
    const response = await get(prefix + '/live');
    assert.match(response.body, /"numeric_instance_id":18446744073709551613,/);
    const live: TargetLiveState = response.json();
    assert.equal(live.service, service);
    assert.equal(live.snapshot?.service, service);
    assert.equal(live.info?.service, service);
    assert.equal(live.error, null);
    assert.equal(live.storageError, null);
    assert.equal(live.events[0].seq, 1);
    assert.equal(live.window10s?.decode_tokens_per_second, 10);
    assert.ok(live.summary5s.decodeTps! > 0);
    assert.equal(live.activeRequests.length, 1);
    assert.equal(live.recentRequests.length, 1);
    const session = (await get(prefix + '/sessions')).json()[0];
    assert.equal(session.sessionId, live.sessionId);
    const query =
      '?session=' +
      encodeURIComponent(session.sessionId) +
      '&from=' +
      (Date.now() - 20_000) +
      '&to=' +
      Date.now();
    const historical = await get(prefix + '/history' + query + '&points=60');
    assert.match(historical.body, /"numeric_instance_id":18446744073709551613,/);
    const result = historical.json();
    assert.equal(result.buckets, undefined);
    const extended = (
      await get(prefix + '/history' + query + '&points=60&include_buckets=1')
    ).json();
    assert.equal(extended.buckets.length, result.points.length);
    assert.ok(extended.buckets[0].counters.committed_decode > 0);
    assert.ok(extended.buckets[0].histograms.ttft.bins.length);
    assert.ok(result.points.length);
    assert.ok(result.summary.pdTransfer.count > 0);
    assert.equal(result.targetId, id);
    assert.equal(
      (await get(prefix + '/requests' + query + '&state=active')).json().items[0].request_id,
      500,
    );
    assert.equal(
      (await get(prefix + '/requests' + query + '&state=recent&q=span-1')).json().items.length,
      1,
    );
  }
  const direct = api + 'local/step-timing';
  assert.deepEqual((await post(direct, { enabled: false })).json(), { step_timing_enabled: false });
  assert.equal(serve.state.timing, false);
  assert.equal((await post(direct, { enabled: 'true' })).statusCode, 400);
  assert.equal((await post(direct, { enabled: true, other: true })).statusCode, 400);
  assert.equal((await post(api + 'pool/step-timing', { enabled: false })).statusCode, 400);
  assert.equal((await get(api + 'local/workers/node:1/info')).statusCode, 400);
  const worker = api + 'pool/workers/node:1';
  assert.equal((await get(worker + '/info')).json().instance_id, 'node:1');
  assert.equal(
    (await get(worker + '/snapshot')).json().context.shards[0].device.tracks[0].live_pages,
    7,
  );
  assert.equal((await get(worker + '/snapshot?detail=compact')).json().context.shards, undefined);
  assert.equal(
    (await get(worker + '/requests?state=active&limit=5&ingress=direct')).json().active[0].phase,
    'queued',
  );
  assert.ok(
    router.state.paths.includes('/obs/workers/node:1/requests?state=active&limit=5&ingress=direct'),
  );
  assert.equal((await get(worker + '/events/recent?limit=4&since_seq=1')).json().events.length, 0);
  assert.ok(router.state.paths.includes('/obs/workers/node:1/events/recent?limit=4&since_seq=1'));
  assert.deepEqual((await post(worker + '/step-timing', { enabled: false })).json(), {
    step_timing_enabled: false,
  });
  assert.equal(router.state.timing, false);
  assert.equal((await get(api + 'unknown/live')).statusCode, 404);
  assert.equal((await get(api + 'pool/history?points=0')).statusCode, 400);
  assert.equal((await get(api + 'pool/events?cursor=bad')).statusCode, 400);
  assert.equal((await get(api + 'pool/history?from=5&to=2')).statusCode, 400);
  assert.equal((await get(api + 'pool/history?session=unknown')).statusCode, 404);
  const forwarded = () => router.state.paths.filter((path) => path.includes('/workers/')).length;
  const count = forwarded();
  for (const wid of ['..', '.', 'a/b', 'bad?query', 'user@host', 'a\\b', 'a#fragment']) {
    assert.throws(() => getWorkerInfo(router.url, wid, new AbortController().signal));
    const invalid = api + 'pool/workers/' + encodeURIComponent(wid);
    assert.ok([400, 404].includes((await get(invalid + '/info')).statusCode));
    assert.ok(
      [400, 404].includes((await post(invalid + '/step-timing', { enabled: true })).statusCode),
    );
  }
  assert.equal(forwarded(), count);

  serve.publish(2);
  await until(() => local.live().events[0]?.seq === 2, 'split SSE frame');
  serve.cut();
  serve.publish(3);
  await until(() => local.live().events[0]?.seq === 3, 'event replay after disconnect');
  assert.ok(serve.state.resumes.includes('2'));
  assert.ok(serve.state.backfills.includes(2));
  serve.publish(3);
  serve.publish(4);
  await until(() => local.live().events[0]?.seq === 4, 'events after replay');
  assert.deepEqual(
    (await get(api + 'local/events?component=engine'))
      .json()
      .items.map((e: { seq: number }) => e.seq),
    [4, 3, 2, 1],
  );
  assert.equal(
    (await get(api + 'local/events?request_id=3&level=info&q=step')).json().items.length,
    1,
  );
  assert.equal((await get(api + 'pool/events')).json().items.length, 1);

  const previous = local.descriptor().sessionId;
  serve.cut();
  serve.state.started = Date.now();
  serve.state.events = [event(1, Date.now())];
  serve.state.sample = serve.state.metricSample = 0;
  await until(
    () => local.descriptor().sessionId !== previous && local.live().events[0]?.seq === 1,
    'restart',
  );
  assert.equal(history.sessions('local').length, 2);
  assert.equal(local.live().summary5s.coveredMs, 0);
  assert.equal(
    (await get(api + 'local/events?session=' + encodeURIComponent(previous!))).json().items.length,
    4,
  );
  serve.state.offline = true;
  serve.cut();
  await until(() => !local.descriptor().connected, 'local disconnect');
  assert.ok(local.descriptor().error);
  assert.equal(pool.descriptor().connected, true);
  assert.equal((await get('/api/health')).statusCode, 200);
  serve.state.offline = false;
  await until(
    () => local.descriptor().connected && local.descriptor().eventsConnected,
    'local recovery',
  );
  assert.equal(local.descriptor().error, null);
});

test('slow samples report actual coverage and a warm router join leaves one clean gap', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: Date.now() });
  const router = await mockService(t, 'router');
  const interval = 15_000;
  const config = parseConfig({ sampling_interval_ms: interval, target_url: router.url });
  const history = new History(':memory:');
  const manager = new CollectorManager(config, history);
  const target = manager.get('local')!;
  t.after(async () => {
    await manager.stop();
    history.close();
  });
  const start = Date.now();
  const advance = async () => {
    t.mock.timers.tick(interval);
    await until(() => target.descriptor().lastSampleAt === Date.now(), 'next slow sample');
    return target.live();
  };
  manager.start();
  await until(() => target.live().eventsConnected, 'router baseline');
  const first = await advance();
  assert.equal(first.summary5s.coveredMs, interval);
  assert.equal(first.histogramCoveredMs, interval);
  assert.equal(first.histograms.ttft.count, 1);
  const second = await advance();
  assert.equal(second.summary5s.coveredMs, interval);
  assert.equal(second.histogramCoveredMs, 2 * interval);
  assert.equal(second.histograms.ttft.count, 2);
  router.state.warmWorker = true;
  const joined = await advance();
  assert.equal(joined.summary5s.decodeTps, null);
  const next = await advance();
  assert.ok(Math.abs(next.summary5s.decodeTps! - 10 / 15) < 1e-9);
  const result = (await history.query('local', next.sessionId!, start, Date.now(), 480))!;
  assert.equal(result.summary.counters.committed_decode, 30);
  assert.equal(result.points.length, 3);
  for (const point of result.points) assert.ok(Math.abs(point.decode! - 10 / 15) < 1e-9);
});

test('terminal-only persistence deduplicates ledger replays and filters errors, slow requests and disabled history', async (t) => {
  const serve = await mockService(t, 'serve');
  const at = Date.now() - 4000;
  const records = [
    request(1, at),
    request(2, at, 'failed'),
    request(3, at, 'cancelled'),
    request(4, at, 'rejected'),
    request(5, at),
    request(6, at),
    request(7, at, 'queued'),
  ];
  records[4].timings_ms.ttft = 2000;
  records[5].timings_ms.e2e = 2100;
  serve.state.recent = records.reverse();
  const config = parseConfig({
    sampling_interval_ms: 500,
    targets: ['all', 'errors_and_slow', 'off'].map((mode) => ({
      id: mode,
      url: serve.url,
      request_history_mode: mode,
    })),
  });
  const history = new History(':memory:');
  const writes = t.mock.method(history, 'saveRequests');
  const manager = new CollectorManager(config, history);
  t.after(async () => {
    await manager.stop();
    history.close();
  });
  manager.start();
  await until(
    () => serve.state.paths.filter((p) => p.startsWith('/obs/requests')).length >= 9,
    'three request polls per target',
  );
  assert.equal(writes.mock.callCount(), 2);
  for (const [mode, expected] of [
    ['all', [6, 5, 4, 3, 2, 1]],
    ['errors_and_slow', [6, 5, 4, 3, 2]],
    ['off', []],
  ] as const) {
    const live = manager.get(mode)!.live();
    assert.equal(live.activeRequests[0].request_id, 500);
    assert.equal(live.recentRequests.length, 7);
    const rows = history.requestPage(mode, live.sessionId!, {
      from: 0,
      to: Date.now(),
      limit: 100,
    });
    assert.deepEqual(
      rows.items.map((row) => row.request_id),
      expected,
    );
  }
});

test('cold outage leaves health available and a collector restart resumes the persisted event cursor', async (t) => {
  const serve = await mockService(t, 'serve');
  serve.state.offline = true;
  const config = parseConfig({ sampling_interval_ms: 500, target_url: serve.url });
  const history = new History(':memory:');
  const first = new CollectorManager(config, history);
  const app = createApi(first);
  const next = new CollectorManager(config, history);
  t.after(async () => {
    await app.close();
    await first.stop();
    await next.stop();
    history.close();
  });
  first.start();
  const target = first.get('local')!;
  await until(() => !!target.descriptor().error, 'cold connection failure');
  assert.equal((await app.inject('/api/health')).statusCode, 200);
  assert.equal(target.live().service, null);
  assert.equal(target.live().snapshot, null);
  assert.equal(target.live().summary5s.decodeTps, null);
  serve.state.offline = false;
  await until(() => target.live().eventsConnected, 'cold connection recovery');
  serve.publish(2);
  await until(() => target.live().events[0]?.seq === 2, 'persisted event');
  await first.stop();
  serve.publish(3);
  next.start();
  await until(() => next.get('local')!.descriptor().eventsConnected, 'collector restart');
  assert.equal(serve.state.resumes.at(-1), '2');
  assert.deepEqual(
    next
      .get('local')!
      .live()
      .events.map((e) => e.seq),
    [3, 2, 1],
  );
  assert.equal(history.sessions('local').length, 1);
});
