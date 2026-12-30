import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import Database from 'better-sqlite3';
import { History, InvalidCursor } from '../server/history.js';
import { computeInterval } from '../server/statistics.js';
import { extractRouterFrame, extractServeFrame } from '../server/ninfer_client.js';
import { parseHistograms } from '../server/prometheus.js';
import {
  event,
  metrics,
  request,
  routerInfo,
  routerSnapshot,
  serveInfo,
  serveSnapshot,
} from './fixtures.js';

const HOUR = 3600_000,
  MIN = 60_000;
const now = Math.floor(Date.now() / HOUR) * HOUR;
const start = now - 2 * HOUR;
const all = { from: 0, to: Date.now(), limit: 100 };
const info = serveInfo(start);
function file(t: TestContext) {
  mkdirSync('.agent-tmp', { recursive: true });
  const dir = mkdtempSync(resolve('.agent-tmp/history-'));
  t.after(() => rmSync(dir, { force: true, recursive: true }));
  return resolve(dir, 'history.sqlite');
}

function tick(targetId: string, sessionId: string, n: number, at: number, elapsed = 1000) {
  const frame = (i: number, time: number) =>
    extractServeFrame(serveSnapshot(i, time), sessionId, parseHistograms(metrics('serve', i)));
  const last = frame(n, at);
  return {
    targetId,
    sessionId,
    info,
    at,
    bounds: last.bounds,
    bucket: computeInterval(frame(n - 1, at - elapsed), last)!,
  };
}

test('WAL, target and session isolation, idempotent fine writes, restart-safe rollups', async (t) => {
  const path = file(t);
  const first = new History(path);
  first.saveTick(tick('a', 'same', 1, start + 500, 500));
  first.saveTick(tick('a', 'same', 1, start + 500, 500));
  first.saveTick(tick('a', 'different', 1, start + 1000));
  first.saveTick(tick('b', 'same', 1, start + 1000));
  first.close();
  const reader = new Database(path, { readonly: true });
  assert.equal(reader.pragma('journal_mode', { simple: true }), 'wal');
  reader.close();
  const history = new History(path);
  t.after(() => history.close());
  history.saveTick(tick('a', 'same', 2, start + 1000, 500));
  history.saveTick(tick('a', 'same', 3, start + MIN + 1000));
  history.saveTick(tick('a', 'same', 4, start + HOUR + 1000));
  assert.equal(history.sessions('a').length, 2);
  assert.equal(history.sessions('a')[0].firstSeen, start + 500);
  assert.equal(history.sessions('b').length, 1);
  assert.equal(await history.query('b', 'different', start, now, 1), null);
  assert.equal((await history.query('b', 'same', start, now, 1))!.summary.ttft.count, 1);
  for (const [points, resolution] of [
    [500, MIN],
    [2, HOUR],
  ]) {
    const result = (await history.query('a', 'same', start, now, points))!;
    assert.equal(result.resolutionMs, resolution);
    assert.equal(result.summary.coveredMs, 3000);
    assert.equal(result.summary.ttft.count, 4);
    assert.equal(result.summary.ttft.mean, 10);
    assert.equal(result.summary.counters.committed_decode, 40);
    assert.equal(result.summary.decodeTps, 40 / 3);
    assert.equal(result.points[0].decodeMax, 20);
    assert.equal(result.points.at(-1)?.decodeMin, 10);
    assert.equal(result.info.service, 'serve');
  }
  const partial = (await history.query('a', 'same', start + 500, start + HOUR + 500, 1))!;
  assert.equal(partial.summary.ttft.count, 2);
  assert.equal(partial.summary.coveredMs, 1500);
  assert.equal(partial.summary.gauges.decode_tps[2], 10);
  assert.equal(partial.summary.gauges.decode_tps[3], 20);
  const fine = (await history.query('a', 'same', start, start + 500, 10))!;
  assert.equal(fine.resolutionMs, 1000);
  assert.equal(fine.summary.coveredMs, 500);
});

test('six-hour router history uses minute rollups, exact edges and compact peak pressure points', async (t) => {
  const history = new History(':memory:');
  t.after(() => history.close());
  const from = now - 6 * HOUR + 1000,
    to = from + 6 * HOUR;
  for (const [at, peak] of [
    [from, 1],
    [from + 1000, 0.25],
    [from + MIN + 1000, 0.5],
    [from + MIN + 2000, 1],
    [to, 0.75],
    [to + 1000, 1],
  ]) {
    const before = extractRouterFrame(routerSnapshot(0, at - 1000), 's');
    const after = routerSnapshot(1, at);
    after.cluster_totals.peak_pressure_ratio = peak;
    history.saveTick({
      targetId: 'pool',
      sessionId: 's',
      at,
      info: routerInfo(from),
      bounds: {},
      bucket: computeInterval(before, extractRouterFrame(after, 's')),
    });
  }
  const result = (await history.query('pool', 's', from, to, 480))!;
  assert.equal(result.resolutionMs, MIN);
  assert.equal(result.buckets, undefined);
  assert.equal(result.summary.coveredMs, 4000);
  assert.deepEqual(
    result.points.map((p) => [p.at, p.peakPressure, p.peakPressureMin, p.peakPressureMax]),
    [
      [from + 1000, 0.25, 0.25, 0.25],
      [from + MIN + 2000, 0.75, 0.5, 1],
      [to, 0.75, 0.75, 0.75],
    ],
  );
  for (const [span, resolution] of [
    [HOUR - 1, 1000],
    [HOUR, MIN],
    [24 * HOUR, MIN],
    [48 * HOUR, HOUR],
    [7 * 24 * HOUR, HOUR],
    [30 * 24 * HOUR, HOUR],
  ]) {
    assert.equal((await history.query('pool', 's', to - span, to, 480))!.resolutionMs, resolution);
  }
});

test('session inventory is effective at the requested end and only changes with inventory data', async (t) => {
  const path = file(t);
  const history = new History(path);
  t.after(() => history.close());
  const save = (at: number, id: string) => {
    const info = routerInfo(start);
    info.workers[0].instance_id = id;
    info.timestamp_unix_ms = at;
    info.monotonic_ns = (at - start) * 1e6;
    history.saveTick({ targetId: 'pool', sessionId: 's', at, info, bounds: {}, bucket: null });
  };
  save(start, 'A');
  save(start + 1000, 'A');
  save(start + 2000, 'B');
  save(start + 3000, 'B');
  const workerAt = async (to: number) => {
    const { info } = (await history.query('pool', 's', to - 1000, to, 480))!;
    assert.equal(info.service, 'router');
    return info.workers[0].instance_id;
  };
  assert.equal(await workerAt(start - 1), 'A');
  assert.equal(await workerAt(start + 1999), 'A');
  assert.equal(await workerAt(start + 2000), 'B');
  assert.equal(await workerAt(start + 3000), 'B');
  const db = new Database(path, { readonly: true });
  t.after(() => db.close());
  assert.equal(db.prepare('SELECT COUNT(*) FROM session_inventories').pluck().get(), 2);
});

test('request pagination mixes current active rows with persistent terminals without writing active rows', (t) => {
  const history = new History(':memory:');
  t.after(() => history.close());
  const records = [request(1, start), request(2, start, 'failed'), request(3, start)];
  const active = [request(4, start, 'queued')];
  records[1].route_mode = 'pd';
  records[1].ingress = 'router';
  assert.equal(history.saveRequests('a', 's', records), 3);
  assert.equal(history.saveRequests('a', 's', records), 0);
  history.saveRequests('b', 's', [records[0]]);
  const page = history.requestPage('a', 's', { ...all, limit: 2 }, active);
  assert.deepEqual(
    page.items.map((r) => r.request_id),
    [4, 3],
  );
  const next = history.requestPage('a', 's', { ...all, limit: 2, cursor: page.next! }, active);
  assert.deepEqual(
    next.items.map((r) => r.request_id),
    [2, 1],
  );
  assert.equal(next.next, null);
  assert.equal(history.requestPage('a', 's', { ...all, state: 'active' }).items.length, 0);
  assert.deepEqual(
    history.requestPage('a', 's', { ...all, state: 'active' }, active).items,
    active,
  );
  assert.equal(history.requestPage('a', 's', { ...all, state: 'recent' }, active).items.length, 3);
  assert.deepEqual(
    history.requestPage(
      'a',
      's',
      {
        ...all,
        state: 'failed',
        route_mode: 'pd',
        ingress: 'router',
        api: 'text',
        model: 'sample',
        worker: 'a',
        q: 'SPAN-2',
        from: start + 50,
      },
      active,
    ).items,
    [records[1]],
  );
  assert.equal(history.requestPage('a', 's', { ...all, from: start + 101 }).items.length, 0);
  assert.equal(history.requestPage('a', 's', { ...all, q: '%' }).items.length, 0);
  assert.throws(() => history.requestPage('a', 's', { ...all, cursor: 'bad' }), InvalidCursor);
});

test('events deduplicate by target and session, page on sequence ties and filter correlated fields', (t) => {
  const history = new History(':memory:');
  t.after(() => history.close());
  const rows = [event(1, start), event(2, start), event(3, start + 1)];
  rows[0].level = 'warn';
  history.saveEvents('a', 's', rows);
  history.saveEvents('a', 's', rows);
  history.saveEvents('b', 's', [event(1, start)]);
  history.saveEvents('a', 'other', [event(1, start)]);
  assert.equal(history.latestSequence('a', 's'), 3);
  const page = history.eventPage('a', 's', { ...all, limit: 2 });
  assert.deepEqual(
    page.items.map((e) => e.seq),
    [3, 2],
  );
  assert.deepEqual(history.eventPage('a', 's', { ...all, cursor: page.next! }), {
    items: [rows[0]],
    next: null,
  });
  assert.deepEqual(
    history.eventPage('a', 's', {
      ...all,
      level: 'warn',
      component: 'engine',
      q: 'Timing',
      request_id: 1,
    }).items,
    [rows[0]],
  );
  assert.equal(history.eventPage('b', 's', { ...all, level: 'warn' }).items.length, 0);
  assert.equal(history.eventPage('a', 's', { ...all, from: start + 1 }).items.length, 1);
});

test('reopening marks only interrupted rows and preserves completed outcomes', (t) => {
  const path = file(t);
  const history = new History(path);
  history.saveRequests('a', 's', [request(1, start), request(2, start)]);
  history.close();
  const db = new Database(path);
  db.exec("UPDATE requests SET terminal=0,phase='queued' WHERE request_id=1");
  db.close();
  const reopened = new History(path);
  t.after(() => reopened.close());
  assert.deepEqual(
    reopened.requestPage('a', 's', all).items.map((r) => r.phase),
    ['completed', 'interrupted'],
  );
  reopened.saveRequests('a', 's', [request(1, start, 'cancelled')]);
  assert.deepEqual(
    reopened.requestPage('a', 's', all).items.map((r) => r.phase),
    ['completed', 'cancelled'],
  );
});

test('fine expiration preserves coarse data, bounded time pruning removes old sessions', async (t) => {
  const path = file(t);
  const history = new History(path, 1, 2);
  t.after(() => history.close());
  history.saveTick(tick('a', 's', 1, start + 500));
  history.saveRequests('a', 's', [request(1, start)]);
  history.saveEvents(
    'a',
    's',
    Array.from({ length: 2003 }, (_, i) => event(i + 1, start)),
  );
  assert.equal(history.prune(now), false);
  const db = new Database(path, { readonly: true });
  t.after(() => db.close());
  assert.equal(db.prepare('SELECT COUNT(*) FROM metrics WHERE resolution=1000').pluck().get(), 0);
  const old = (await history.query('a', 's', start + 1, start + 600, 10))!;
  assert.equal(old.resolutionMs, MIN);
  assert.deepEqual([old.from, old.to], [start, start + MIN]);
  assert.equal(old.summary.ttft.count, 1);
  const later = now + 48 * HOUR;
  assert.equal(history.prune(later), true);
  const left = history.eventPage('a', 's', all).items.length;
  assert.ok(left >= 3 && left < 100);
  assert.equal(history.prune(later), false);
  assert.equal(history.requestPage('a', 's', all).items.length, 0);
  assert.equal(history.sessions('a').length, 0);
  assert.equal(db.prepare('SELECT COUNT(*) FROM session_inventories').pluck().get(), 0);
});
