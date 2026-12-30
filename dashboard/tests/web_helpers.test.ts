import assert from 'node:assert/strict';
import test from 'node:test';
import { defaultThemes } from '../shared/default_themes.js';
import { emptyBucket } from '../shared/timeline.js';
import { appendPeaks } from '../web/state/timeline.js';
import type { ChartPoint } from '../shared/types.js';
import { buildUPlotData, pushWorkerRingPoint } from '../web/charts/series.js';
import {
  formatAge,
  formatBytes,
  formatClock,
  formatDateTimeLocal,
  formatDuration,
  formatGbps,
  formatInt,
  formatMs,
  formatPct,
  formatRate,
  formatRatio,
  formatTokens,
  formatTopology,
} from '../web/format.js';
import { workerLatencies } from '../web/latency.js';
import { filterEvents, filterRequests } from '../web/state/ledger.js';
import { tabs, coerceTab } from '../web/tabs.js';
import { resolveTheme } from '../web/theme.js';
import { event, request, serveInfo, serveSnapshot } from './fixtures.js';

test('formatters distinguish binary storage, decimal network rates and ratios', () => {
  assert.equal(formatBytes(0), '0 B');
  assert.equal(formatBytes(1536), '1.5 KiB');
  assert.equal(formatBytes(3 * 1024 ** 3), '3 GiB');
  assert.equal(formatRate(1234.56), '1,234.6 tok/s');
  assert.equal(formatTokens(4200), '4,200 tok');
  assert.equal(formatMs(0.125), '0.125 ms');
  assert.equal(formatGbps(10.25), '10.25 Gbit/s');
  assert.equal(formatPct(0.125), '12.5%');
  assert.equal(formatRatio(-0.5678), '-0.568');
  assert.equal(formatDuration(3725), '1h 2m');
  assert.equal(formatAge(1250, 5000), '3s ago');
  const at = new Date(2026, 5, 21, 9, 8, 7, 9).getTime();
  assert.equal(formatClock(at, true), '09:08:07.009');
  assert.equal(formatDateTimeLocal(at), '2026-06-21T09:08:07');
  for (const f of [
    formatBytes,
    formatMs,
    formatTokens,
    formatRate,
    formatGbps,
    formatPct,
    formatRatio,
    formatInt,
    formatDuration,
    formatAge,
    formatClock,
    formatDateTimeLocal,
  ]) {
    for (const value of [null, undefined, NaN, Infinity]) assert.equal(f(value), '—');
  }
});
test('topology omits unit axes and the derived KV axis', () => {
  const t = serveInfo().topology;
  assert.equal(formatTopology(null), '—');
  assert.equal(formatTopology(t), '1 GPU');
  assert.equal(formatTopology({ ...t, world_size: 2, tp: 2, dcp: 2, kv_cp: 2 }), 'TP2·DCP2');
  assert.equal(formatTopology({ ...t, world_size: 8, dp: 8, ep: 8, vocab_tp: 8 }), 'DP8·EP8·VTP8');
});
test('theme preference, configured default, and built-in fallback resolve in order', () => {
  const custom = { ...defaultThemes[1], id: 'custom', name: 'Custom' };
  const themes = [...defaultThemes, custom];
  assert.equal(resolveTheme().id, 'paper');
  assert.equal(resolveTheme('ember').scheme, 'dark');
  assert.equal(resolveTheme('custom', themes, 'ember'), custom);
  assert.equal(resolveTheme(undefined, themes, 'custom'), custom);
  assert.equal(resolveTheme('removed', themes, 'ember').id, 'ember');
  assert.equal(resolveTheme('invalid', themes, 'removed').id, 'paper');
  assert.equal(resolveTheme('invalid', []).id, 'paper');
});
test('Serve and Router navigation retains only tabs supported in the destination', () => {
  assert.deepEqual(tabs.serve, ['overview', 'execution', 'memory', 'requests', 'events']);
  assert.deepEqual(tabs.router, ['overview', 'topology', 'requests', 'events']);
  assert.equal(coerceTab('router', 'memory'), 'overview');
  assert.equal(coerceTab('serve', 'topology'), 'overview');
  assert.equal(coerceTab('router', 'requests'), 'requests');
  assert.equal(coerceTab('serve', 'events'), 'events');
  assert.equal(coerceTab('unknown', 'invalid'), 'overview');
});
test('a disconnected interval separates every mean and envelope with an aligned null', () => {
  const points: ChartPoint[] = [];
  for (const i of [1, 2, 5]) pushWorkerRingPoint(points, serveSnapshot(i - 1), serveSnapshot(i));
  Object.assign(points[0], { decodeMin: 2, decodeMax: 19 });
  points[1].active = null;
  const [x, active, decode, high, low] = buildUPlotData(points, ['active', 'decode']);
  assert.equal(x.length, 4);
  assert.ok(x[2] > 2000 && x[2] < 4000);
  assert.deepEqual(active, [4, null, null, 4]);
  assert.deepEqual(decode, [10, 10, null, 10]);
  assert.deepEqual(high, [19, 10, null, 10]);
  assert.deepEqual(low, [2, 10, null, 10]);
  assert.deepEqual(buildUPlotData([], ['active']), [[], []]);
  assert.deepEqual(buildUPlotData(points, ['active'], 2000)[0], [1000, 2000, 5000]);
});
test('worker rates use monotonic time, all decode-bearing steps, and latest gauges', () => {
  const before = serveSnapshot(4, 8000),
    s = serveSnapshot(5, 9600);
  s.monotonic_ns = before.monotonic_ns + 500_000_000;
  s.context.device.pressure_ratio = 0.61;
  s.context.device.occupancy_ratio = 0.91;
  s.context.host.pressure_ratio = 0.24;
  s.step_timing.enabled = false;
  const ring: ChartPoint[] = [];
  pushWorkerRingPoint(ring, null, before);
  assert.equal(ring.length, 0);
  pushWorkerRingPoint(ring, before, s);
  const [p] = ring;
  assert.equal(p.at, 9600);
  assert.equal(p.coveredMs, 500);
  assert.equal(p.decode, 20);
  assert.equal(p.prefill, 80);
  assert.equal(p.stepMs, 3);
  assert.equal(p.devicePressure, 0.61);
  assert.equal(p.deviceOccupancy, 0.91);
  assert.equal(p.hostPressure, 0.24);
  assert.equal(p.gpuActiveMs, null);
  assert.equal(p.pdBandwidthGbps, 4);
  const idle = serveSnapshot(5, 10600);
  pushWorkerRingPoint(ring, s, idle);
  assert.equal(ring[1].decode, 0);
  assert.equal(ring[1].stepMs, null);
  assert.equal(ring[1].pdBandwidthGbps, null);
  assert.equal(ring[1].gpuActiveMs, 1);
});
test('worker chart memory stays bounded and counter resets do not draw negative spikes', () => {
  const ring: ChartPoint[] = [];
  for (let i = 1; i <= 155; i++) pushWorkerRingPoint(ring, serveSnapshot(i - 1), serveSnapshot(i));
  assert.equal(ring.length, 120);
  assert.equal(ring[0].at, 36000);
  assert.equal(ring[119].at, 155000);
  pushWorkerRingPoint(ring, serveSnapshot(155), serveSnapshot(155));
  assert.equal(ring.length, 120);
  pushWorkerRingPoint(ring, serveSnapshot(155), serveSnapshot(156), 3);
  assert.deepEqual(
    ring.map((p) => p.at),
    [154000, 155000, 156000],
  );
  pushWorkerRingPoint(ring, serveSnapshot(156), serveSnapshot(1, 157000));
  assert.equal(ring.length, 0);
});
test('live filters preserve ledger membership and correlate request and trace identifiers', () => {
  const active = [request(1, 1, 'decoding')],
    recent = [request(2, 2, 'failed')];
  const filters = {
    state: 'active',
    q: '',
    api: '',
    model: '',
    ingress: '',
    route_mode: '',
    worker: '',
  };
  assert.deepEqual(filterRequests(active, recent, filters), active);
  assert.deepEqual(
    filterRequests(active, recent, { ...filters, state: 'failed', worker: 'b', q: 'SPAN-2' }),
    recent,
  );
  assert.deepEqual(
    filterRequests(active, recent, { ...filters, state: 'recent', worker: 'c' }),
    [],
  );
  const events = [event(1, 1), event(2, 2)];
  assert.deepEqual(
    filterEvents(events, { level: 'info', component: 'engine', request_id: '2', q: 'SPAN' }),
    events.slice(1),
  );
});
test('worker distributions count completed requests and preserve the overflow bin', () => {
  const a = request(1, 1000),
    b = request(2, 2000);
  a.timings_ms.e2e = 120_000;
  b.timings_ms.pd_transfer = 15;
  b.timings_ms.queue = 0;
  const result = workerLatencies([a, b, request(3, 3000, 'failed')]);
  assert.equal(result.e2e.count, 2);
  assert.equal(result.e2e.p50, 100);
  assert.equal(result.e2e.p99, 120_000);
  assert.equal(result.e2e.bins.at(-1), 1);
  assert.equal(result.pdTransfer.count, 1);
  assert.equal(result.queue.count, 2);
  assert.equal(workerLatencies([]).ttft.p50, null);
});
test('router peak pressure retains extrema and gaps across incremental history reads', () => {
  const points: ChartPoint[] = [],
    peaks: ChartPoint[] = [];
  for (const i of [1, 2, 4]) pushWorkerRingPoint(points, serveSnapshot(i - 1), serveSnapshot(i));
  const buckets = points.map((p, i) => {
    const b = emptyBucket(p.start);
    b.end = p.at;
    b.coveredMs = p.coveredMs;
    b.gauges.peak_pressure_ratio = [800, 1000, 0.7, i === 1 ? 0.99 : 0.9, 0.8];
    return b;
  });
  appendPeaks(peaks, { points: points.slice(0, 1), buckets: buckets.slice(0, 1) }, 5000);
  appendPeaks(peaks, { points: points.slice(1), buckets: buckets.slice(1) }, 5000);
  assert.equal(peaks.length, 2);
  assert.equal(peaks[0].coveredMs, 2000);
  assert.equal(peaks[0].devicePressure, 0.99);
  assert.equal(peaks[0].devicePressureMin, 0.7);
  assert.deepEqual(buildUPlotData(peaks, ['devicePressure'])[1], [0.99, null, 0.9]);
});
